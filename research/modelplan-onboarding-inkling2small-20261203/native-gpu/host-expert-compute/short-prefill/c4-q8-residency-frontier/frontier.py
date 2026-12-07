"""Measure larger equal-VRAM expert caches against disjoint solo and four-user routes."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
ADAPT = SHORT / "c4-q8-adaptive-residency"
SOLO = SHORT / "c1-q8-expert-residency"
FIXED = SHORT / "kv-c4-k8v5/fixed-residency"
PROMPTS = SHORT / "kv-c4-k8v5/prompt-grants"
STOCK = (
    SHORT
    / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json"
)
HEADERS = SHORT.parent / "pure-mel-q8/pure-mel-q8-package/header-bundle"
sys.path.insert(0, str(ADAPT))
from price import geometry
from static import native_geometry, select


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def prefix_bytes(mask, full):
    return (mask * full).sum(axis=(-1, -2), dtype=np.int64)


def write(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def inputs():
    p = PROMPTS / "schedules.json.gz"
    q = json.loads(gzip.decompress(p.read_bytes()))
    route = PROMPTS / "prompt-routes.txt"
    assert sha(route) == q["source_sha256"][route.name]
    members = read(SHORT / "descriptors/input.json")["members"]
    assert (
        q["cases"] == [m["case"] for m in members]
        and len(set(m["token_sha256"] for m in members)) == 8
    )
    train = [i for i in range(8) if i not in q["c4_slots"]]
    test = q["c4_slots"]
    assert test == [1, 2, 3, 4]
    prefills = np.split(
        np.loadtxt(route, dtype="<u2").reshape(-1, 48, 8), np.cumsum(q["lengths"])[:-1]
    )
    assert [len(r) for r in prefills] == q["lengths"]
    visited = np.zeros((8, 48, 384), dtype=bool)
    counts = np.zeros((48, 384), dtype=np.float64)
    for i, rows in enumerate(prefills):
        for layer in range(48):
            bins = np.bincount(rows[:, layer].ravel(), minlength=384)
            visited[i, layer] = bins > 0
            if i in train:
                counts[layer] += bins / len(rows)
    replay = SHORT / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    known = read(ADAPT / "static/static.json")
    assert sha(replay) == known["fixture_sha256"]
    with np.load(replay, allow_pickle=False) as f:
        joint = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u2")
        host = f["host_bytes"]
        caps = f["slots"]
        names = f["names"].tolist()
    assert joint.shape == (33, 63, 48, 4, 8) and names == known["cases"]
    assert sha(STOCK) == known["policy_sha256"] and np.array_equal(
        caps, read(STOCK)["borrowed_decode_cache_slots"][-1]
    )
    wire = SOLO / "frozen-wire"
    w = read(wire / "inputs.json")
    test_names = [q["cases"][i] for i in test]
    solo = []
    for name in test_names:
        row = w["cases"][name]
        file = wire / row["path"]
        assert sha(file) == row["sha256"]
        solo.append(np.fromfile(file, "<u2").reshape(63, 48, 1, 8))
    return dict(
        checkpoint=q["checkpoint"],
        sources={
            str(p.relative_to(SHORT)): sha(p)
            for p in (
                route,
                PROMPTS / "schedules.json.gz",
                STOCK,
                replay,
                wire / "inputs.json",
                FIXED / "mean/frozen-policy.json",
                SHORT / "descriptors/input.json",
            )
        },
        counts=counts,
        host=host,
        solo=np.asarray(solo),
        joint=joint,
        solo_prefill=visited[test],
        joint_prefill=np.broadcast_to(visited[test].any(axis=0), (len(joint), 48, 384)),
        train_names=[q["cases"][i] for i in train],
        test_names=test_names,
        token_hashes=[m["token_sha256"] for m in members],
        offsets=names,
    )


def ranked_donors(data, full, eligible):
    frozen = read(FIXED / "mean/frozen-policy.json")
    assert frozen["checkpoint"] == data["checkpoint"] and frozen[
        "policy_sha256"
    ] == sha(STOCK)
    assert len(frozen["training_token_sha256"]) == 8 and set(
        frozen["training_token_sha256"].values()
    ).isdisjoint(data["token_hashes"])
    first = select(frozen["moves"], full, 4 << 30)
    ranked = select(frozen["moves"], full, 1 << 60)
    assert len(first) == 339 and len(ranked) == 680
    # The byte-budget selector can fit a smaller expert after skipping a larger one.
    seen = set(first)
    prefix = first + [e for e in ranked if e not in seen]
    seen = set(prefix)
    remaining = [
        (int(l), int(e))
        for l, e in zip(*np.nonzero(eligible))
        if (int(l), int(e)) not in seen
    ]
    remaining.sort(key=lambda pair: (data["counts"][pair], pair))
    donors = prefix + remaining
    assert len(set(donors)) == len(donors) and all(eligible[k] for k in donors)
    return donors


def policy(base, donors, host, old_file):
    costs = host.copy()
    delta = np.zeros(48, dtype=np.int64)
    backing = np.zeros(host.shape, dtype="u1")
    fixed = [set(s) for s in base["device_resident_ids"]]
    for layer, expert in old_file:
        backing[layer, expert] = 1
        assert host[layer, expert] > 0
    for layer, expert in donors:
        fixed[layer].remove(expert)
        delta[layer] += 1
        backing[layer, expert] = 2
        costs[layer, expert] = host[layer].max()
    clone = dict(
        base,
        device_resident_ids=[sorted(v) for v in fixed],
        decode_cache_slots=(base["decode_cache_slots"] + delta).tolist(),
        borrowed_decode_cache_slots=(
            np.array(base["borrowed_decode_cache_slots"]) + delta
        ).tolist(),
    )
    return clone, costs, backing


def compile_binaries(work):
    rust = SOLO / "native"
    reference = read(ADAPT / "rank-frontier.json")
    assert all(sha(rust / name) == h for name, h in reference["source_sha256"].items())
    source = HERE / "native/geometry_source.rs"
    assert (
        sha(source)
        == (HERE / "native/geometry-source.txt").read_text().splitlines()[2].split()[0]
    )
    shutil.copyfile(source, work / "native_geometry.rs")
    shutil.copyfile(ADAPT / "loader_geometry.rs", work / "geometry.rs")
    for name, file in [
        ("geometry", work / "geometry.rs"),
        ("replay", HERE / "replay.rs"),
    ]:
        subprocess.run(
            [
                "rustc",
                "-A",
                "dead_code",
                "--edition=2024",
                "-O",
                str(file),
                "-o",
                str(work / name),
            ],
            check=True,
        )


def replay(work, width, cohorts, costs, caps, backing, visited):
    for name, dtype, value in [
        ("routes", "<u2", cohorts),
        ("costs", "<u4", costs),
        ("caps", "<u4", caps),
        ("backing", "u1", backing),
        ("prefill", "u1", visited),
    ]:
        np.asarray(value, dtype).tofile(work / name)
    subprocess.run(
        [
            work / "replay",
            str(width),
            *[
                work / name
                for name in ("costs", "caps", "backing", "routes", "prefill", "output")
            ],
        ],
        check=True,
    )
    return (
        np.fromfile(work / "output", "<u8")
        .astype(np.int64)
        .reshape(len(cohorts), 63, 48, 6)
    )


def spread(values):
    return dict(
        minimum=float(np.min(values)),
        median=float(np.median(values)),
        mean=float(np.mean(values)),
        maximum=float(np.max(values)),
    )


def price(rows, control, visited, costs, base, backing):
    step = rows.sum(axis=2)
    stock = control.sum(axis=2)
    uploads = step[:, :, 0]
    ref = stock[:, :, 0]
    prompt = prefix_bytes(visited, costs)
    base_prompt = prefix_bytes(visited, base)
    prefix = prompt - base_prompt
    gain = (ref - uploads).cumsum(axis=1) - prefix[:, None]
    late = uploads[:, 33:].mean(axis=1)
    stock_late = ref[:, 33:].mean(axis=1)
    breakeven = [
        next((i + 1 for i in range(63) if (g[i:] > 0).all()), None) for g in gain
    ]
    resident = prefix_bytes(visited, costs * (backing == 2)) + step[:, :, 5].sum(axis=1)
    all_files = (
        resident
        + prefix_bytes(visited, costs * (backing == 1))
        + step[:, :, 4].sum(axis=1)
    )
    assert np.all(all_files >= resident) and np.all(
        resident <= costs[backing == 2].sum(dtype=np.int64)
    )
    return dict(
        late_GB=spread(late / 1e9),
        late_fraction_saved=spread(1 - late / stock_late),
        added_prefill_GB=spread(prefix / 1e9),
        net_GB_at_63=spread(gain[:, -1] / 1e9),
        positive_at_63=int((gain[:, -1] > 0).sum()),
        cohorts=len(rows),
        first_sustained_break_even=breakeven,
        late_donor_miss_GB=spread(step[:, 33:, 3].mean(axis=1) / 1e9),
        late_original_file_miss_GB=spread(step[:, 33:, 2].mean(axis=1) / 1e9),
        distinct_file_payload_GB_including_prefill=spread(all_files / 1e9),
        distinct_donor_GB_including_prefill=spread(resident / 1e9),
        prefix_net_GB={
            str(n): spread(gain[:, n - 1] / 1e9) for n in (8, 16, 32, 48, 63)
        },
        late_input_mean_GB_by_layer=(
            rows[:, 33:, :, 0].mean(axis=(0, 1)) / 1e9
        ).tolist(),
    )


def run(prefill_first=False):
    data = inputs()
    base = read(STOCK)
    host = data["host"]
    ledger = read(SHORT / "c4-shard-backing/control/range-ledger.json")
    full, eligible = geometry(HEADERS, ledger, host)
    donors = ranked_donors(data, full, eligible)
    if prefill_first:
        # Ties retain the independently frozen decode-calibration order.
        donors.sort(key=lambda pair: data["counts"][pair])
    old = read(SHORT / "kv-c4-k8v5/extent-backing/whole.json")["disk_backed_experts"]
    proof = read(ADAPT / "rank-frontier.json")
    reference = read(SOLO / "frozen-results.json")
    native_budget = read(SHORT / "c4-shard-backing/control/placement.json")["budget"]
    arms = {}
    controls = {}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        compile_binaries(work)
        geo, tiers = native_geometry(work, native_budget, full, base)
        for n in sorted(
            {0, 339, 512, 680, 1024, 1536, 2048, 3072, 4096, 5120, len(donors)}
        ):
            if n > len(donors):
                continue
            chosen = donors[:n]
            layout, costs, backing = policy(base, chosen, host, old)
            check, more = native_geometry(work, native_budget, full, layout)
            payload = int(full[backing == 2].sum(dtype=np.int64))
            assert (
                check == [geo[0] - payload, geo[1] + payload, geo[2]] and more == tiers
            )
            if n == 339 and not prefill_first:
                assert layout == read(ADAPT / "static/mean_4GiB-policy.json")
            item = dict(
                donors=n,
                fixed=sum(map(len, layout["device_resident_ids"])),
                slots=sum(layout["borrowed_decode_cache_slots"][-1]),
                file_payload_added_GB=payload / 1e9,
                native_gpu_charge_bytes=sum(check),
                native_borrowed_geometry_matches=True,
                ordered_donor_sha256=sha256(
                    np.asarray(chosen, "<u2").tobytes()
                ).hexdigest(),
            )
            for mode, width in [("solo", 1), ("joint", 4)]:
                visited = data[mode + "_prefill"]
                counts = replay(
                    work,
                    width,
                    data[mode],
                    costs,
                    layout["borrowed_decode_cache_slots"][-1],
                    backing,
                    visited,
                )
                if n == 0:
                    controls[mode] = counts
                item[mode] = price(
                    counts, controls[mode], visited, costs, host, backing
                )
                if n == 0 or (n == 339 and not prefill_first):
                    if mode == "joint":
                        check = proof["layouts"]["expanded" if n else "stock"][
                            "native_modes"
                        ]["four_grants_decayed"]["late_GB_per_step"]
                        assert all(
                            np.isclose(
                                check[k], item[mode]["late_GB"][k], rtol=0, atol=1e-10
                            )
                            for k in check
                        )
                    else:
                        assert (
                            abs(
                                item[mode]["late_GB"]["mean"] * 1000
                                - reference["summary"]["adaptive339" if n else "stock"][
                                    "lru"
                                ]["mean_late_MB"]
                            )
                            < 1e-8
                        )
            arms[str(n)] = item
    return dict(
        checkpoint=data["checkpoint"],
        source_sha256=data["sources"],
        geometry_source=(HERE / "native/geometry-source.txt").read_text().splitlines(),
        comparator_sha256=sha(HERE / "replay.rs"),
        donor_selection=(
            "ascending normalized source-prompt frequency, frozen decode order for ties"
            if prefill_first
            else "eight-history decode calibration donors first, then ascending normalized source-prompt frequency"
        ),
        cold_donor_ranking=[list(pair) for pair in donors],
        ranked_fixed_experts=len(donors),
        fallback_training_cases=data["train_names"],
        held_out=data["test_names"],
        arms=arms,
        scope="One fixed placement per budget, ranked only on disjoint calibration inputs by the specified method. Four solo cases and 33 correlated four-user offsets replay actual checkpoint routes from empty mutable slots at the largest short-context tier. Every cohort is charged its complete recorded prompt route union. Solo uses LRU and four-user decode uses production decayed retention. Source-read estimates count weight bytes first touched in the prompt or subsequently missed by GPU cache. Actual storage I/O and tok/s require serving measurements. Native geometry compares permanent, base-slot, shared and borrowed allocations.",
    )


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["prefill-first"]):
        raise SystemExit("expected optional prefill-first")
    prefill_first = bool(sys.argv[1:])
    result = run(prefill_first)
    write(
        HERE / ("prefill-first.json" if prefill_first else "frozen-frontier.json"),
        result,
    )
    for n, x in result["arms"].items():
        print(
            n,
            *[round(x[m]["late_GB"]["mean"], 3) for m in ("solo", "joint")],
            *[round(x[m]["net_GB_at_63"]["median"], 2) for m in ("solo", "joint")],
            round(x["file_payload_added_GB"], 2),
        )
