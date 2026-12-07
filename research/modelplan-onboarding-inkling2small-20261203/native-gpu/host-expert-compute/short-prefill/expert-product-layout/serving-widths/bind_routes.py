"""Bind measured GPU launches to the native router ranks and ordered expert descriptors."""

import gzip
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from profile_shapes import HERE, SHORT, digest, read

INDICES = (
    "expert_upload_bytes",
    "pinned_retained_bytes",
    "gathered_upload_bytes",
    "expert_cache_misses",
)
STOCK = (
    SHORT
    / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json"
)
FIXTURE = SHORT / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
CONTROL = SHORT / "c4-q8-joint-resident"
CAPTURE = SHORT / "c4-q8-host-packs"


def compile_replay(work):
    sources = {
        SHORT
        / "c1-q8-expert-residency/native/expert_waves.rs": "b630254f9c8283c0f6da73bfec18e94edb9303a06ca514d6b43cef6973c427a2",
        SHORT
        / "c1-q8-expert-residency/native/decode_visits.rs": "404c69ce4d9d385f79ef1d2003ddfd34ab3a453d74cb19695463b8803d435260",
        SHORT
        / "c1-q8-expert-residency/native/decode_slots.rs": "97a0f42f5837f68bf247917fc81549503aa75465192e4d9b3d6dfe6ceb70d4ee",
    }
    assert all(digest(path) == h for path, h in sources.items())
    exe = work / "replay"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-A",
            "dead_code",
            "-O",
            HERE / "wave_order.rs",
            "-o",
            exe,
        ],
        check=True,
    )
    return exe


def replay(exe, work, host, slots, picks, positions, slab, resident_first=False):
    values = [host, slots, picks, positions]
    paths = [work / k for k in ("host", "slots", "picks", "positions")]
    out = work / "waves"
    assert list(map(np.shape, values)) == [(48, 384), (48,), (63, 48, 32), (63, 4, 2)]
    assert (
        (np.diff(np.sort(picks.reshape(63, 48, 4, 8), axis=-1), axis=-1) > 0).all()
        and (picks >= 0).all()
        and (picks < 384).all()
    )
    for path, array in zip(paths, values, strict=True):
        np.asarray(array, dtype="<u4").tofile(path)
    subprocess.run(
        [exe, *paths, str(slab), out, str(resident_first).lower()], check=True
    )
    totals = np.zeros((63, 48, len(INDICES)), np.int64)
    waves = {}
    for line in out.read_text().splitlines():
        pos, layer, uploads, pinned, gathered, misses, *tokens = line.split("\t")
        pos, layer = int(pos), int(layer)
        assert (pos, layer) not in waves
        rows = [[int(p) for p in tile.split(",")] for tile in tokens]
        assert sorted(p for group in rows for p in group) == list(range(32))
        waves[pos, layer] = rows
        totals[pos - 1, layer] = list(map(int, (uploads, pinned, gathered, misses)))
    assert len(waves) == 63 * 48
    return totals, waves


def selected_sites(shapes, waves, picks, required=True):
    for step in shapes["steps"]:
        for layer in step["layers"]:
            computed = [len(tile) for tile in waves[step["position"], layer["layer"]]]
            actual = [t["pairs"] for t in layer["tiles"]]
            if computed != actual:
                if required:
                    raise ValueError(
                        f"wave partition differs at position {step['position']}, layer {layer['layer']}"
                    )
                return None
    examples = []
    for cell in shapes["selected_cells"]:
        pos, layer, tile = cell["position"], cell["layer"], cell["tile"]
        pairs = waves[pos, layer][tile]
        ids = [int(picks[pos - 1, layer, p]) for p in pairs]
        assert len(pairs) == cell["width"]
        examples.append(
            dict(
                **cell,
                rank_positions=pairs,
                ordered_experts=ids,
                unique_experts=len(set(ids)),
            )
        )
    return examples


def matched_io(steps, records, rounds):
    assert len(records) == len(rounds) == 63
    for r, t in zip(records, rounds, strict=True):
        positions = [
            [sid, p]
            for (sid, _), p in zip(r["batch"], r["starting_positions"], strict=True)
        ]
        assert positions == t["positions"] and all(
            r["counters"].get(k, 0) == t["counters"].get(k, 0) for k in INDICES
        )
    for s in steps:
        r = records[s["position"] - 1]
        assert (s["input"], s["output"], s["starting_positions"]) == (
            r["batch"],
            r["tokens"],
            r["starting_positions"],
        )


def inputs():
    cert = read(CAPTURE / "route-fixture-check.json")
    assert cert["fixture_sha256"] == digest(FIXTURE)
    with np.load(FIXTURE, allow_pickle=False) as f:
        prices = f["host_bytes"]
        slots = f["slots"]
        picks = (
            f["rows"][f["indexes"][f["names"].tolist().index("synchronous")]]
            .transpose(0, 2, 1, 3)
            .reshape(63, 48, 32)
        )
    slab = read(SHORT / "kv-c4-k8v5/kv-serving.json")["arms"]["q8"]["ready"][
        "shared_expert_upload_bytes"
    ]
    return cert, prices, slots, picks, slab


def live():
    shapes = read(HERE / "winner-shapes.json")
    report = read(CONTROL / "c4-joint-resident.json")
    assert digest(CONTROL / "c4-joint-resident.json") == shapes["report_sha256"]
    archive = CAPTURE / "expert-routes.json.gz"
    capture = read(CAPTURE / "c4-host-packs.json")
    cert = capture["route_capture"]
    assert digest(archive) == cert["archive_sha256"] and cert[
        "timed_matching_grants"
    ] == [63, 63]
    assert (
        capture["package_sha256"]
        == cert["package_sha256"]
        == read(CAPTURE / "job.json")["package_sha256"]
        and capture["checkpoint"] == shapes["checkpoint"]
    )
    records = json.loads(gzip.decompress(archive.read_bytes()))
    arm = shapes["arm"]
    steps = [s for s in report["activity"]["steps"] if s["arm"] == arm]
    rounds = [
        r for r in report["trials"]["resident_first"]["rounds"] if r["arm"] == arm
    ]
    assert len(rounds) == 2
    for r in rounds:
        matched_io(steps, records, r["decode_profile"])
    _, prices, _, _, slab = inputs()
    stock = read(STOCK)
    assert (
        digest(STOCK)
        == read(SHORT / "c4-q8-adaptive-residency/static/static.json")["policy_sha256"]
    )
    stream = []
    pos = []
    for r in records:
        layers = sorted(r["expert_routes"])
        assert [l for l, _ in layers] == list(range(48))
        stream.append([x for _, x in layers])
        pos.append(
            [
                (sid, position)
                for (sid, _), position in zip(
                    r["batch"], r["starting_positions"], strict=True
                )
            ]
        )
    picks = np.array(stream).reshape(63, 48, 32)
    positions = np.array(pos)
    metrics = np.array([[r["counters"].get(k, 0) for k in INDICES] for r in records])
    budget = shapes["steps"]
    checks = [(s["position"], [l["expert_bytes"] for l in s["layers"]]) for s in budget]
    tiers = []
    matches = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        exe = compile_replay(work)
        for i, slots in enumerate(
            [stock["decode_cache_slots"], *stock["borrowed_decode_cache_slots"]]
        ):
            totals, waves = replay(
                exe, work, prices, slots, picks, positions, slab, True
            )
            counters = (totals.sum(axis=1) == metrics).all(axis=1)
            byte_layers = sum(
                int(np.count_nonzero(totals[p - 1, :, 0] == actual))
                for p, actual in checks
            )
            examples = selected_sites(shapes, waves, picks, False)
            tiers.append(
                dict(
                    tier=i,
                    matched_grants=int(counters.sum()),
                    matched_byte_layers=byte_layers,
                    all_marked_widths_match=examples is not None,
                )
            )
            if counters.all() and byte_layers == 96 and examples is not None:
                matches.append((i, examples))
    result = dict(
        checkpoint=shapes["checkpoint"],
        shapes_sha256=digest(HERE / "winner-shapes.json"),
        archive_sha256=digest(archive),
        tier_checks=tiers,
        matched_tiers=[i for i, _ in matches],
        cases=[],
    )
    if len(matches) == 1:
        result["cases"] = matches[0][1]
    return result


if __name__ == "__main__":
    result = live()
    (HERE / "winner-routes.json").write_text(json.dumps(result, indent=2) + "\n")
