"""Measure the value of cross-layer, same-geometry expert-cache slots at equal bytes."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parents[1]
ROOT = SHORT.parent
HEADERS = ROOT / "pure-mel-q8/pure-mel-q8-package/header-bundle"
sys.path[:0] = [
    str(SHORT / "device-read-bandwidth"),
    str(SHORT / "kv-c4-k8v5/cache-retention"),
]
from weight_footprint import price, read
from oracle import exhaustive

POLICIES = {
    "qualified_426_slots": SHORT
    / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json",
    "trial_680_donors_1106_slots": SHORT
    / "c4-q8-residency-frontier/disk/expert-policy.json",
}
METHODS = ("private_oracle", "pooled_oracle", "private_online", "pooled_online")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def geometries(widths, ledger):
    pattern = re.compile(
        r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w[123])\.(mul1|trellis|suh|svh)"
    )
    tensors = [[{} for _ in range(384)] for _ in range(48)]
    for name, receipt in ledger["objects"].items():
        path = HEADERS / (name + ".metadata")
        raw = path.read_bytes()
        assert sha256(raw).hexdigest() == receipt["metadata_sha256"]
        header = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")])
        for key, desc in header.items():
            m = pattern.fullmatch(key)
            if m:
                l, e = map(int, m.groups()[:2])
                role = m.groups()[2:]
                start, end = desc["data_offsets"]
                assert role not in tensors[l][e]
                tensors[l][e][role] = (desc["dtype"], tuple(desc["shape"]), end - start)
    classes = {}
    by_layer = []
    for l, experts in enumerate(tensors):
        exemplar = experts[0]
        assert len(exemplar) == 12 and all(e == exemplar for e in experts)
        assert (
            sum(fields[2] for role, fields in exemplar.items() if role[1] != "mul1")
            == widths[l]
        )
        geometry = tuple(sorted(exemplar.items()))
        by_layer.append(classes.setdefault(geometry, len(classes)))
    return np.asarray(by_layer), len(classes)


def replay(work, histories, fixed, slots, classes, late):
    cases, grants, layers, width = histories.shape
    path = work / "in"
    with path.open("wb") as stream:
        for array in (
            [layers, fixed.shape[1], width, grants, late, cases],
            classes,
            slots,
            fixed,
            histories,
        ):
            np.asarray(array, dtype="<i4").tofile(stream)
    subprocess.run([work / "replay", path, work / "out"], check=True)
    return np.fromfile(work / "out", dtype="<i4").reshape(
        cases, 4, grants - late, layers
    )


def validate(work):
    # Compare the independently exhaustive byte-cache state space on every small
    # trajectory, including simultaneous repeated accesses and unequal reservations.
    rows = np.array(list(product(range(2), repeat=6))).reshape(-1, 3, 2, 1)
    fixed = np.zeros((2, 2), dtype=bool)
    cases = 0
    for caps in ([0, 0], [1, 0], [0, 1], [1, 1], [2, 1]):
        samples = replay(work, rows, fixed, caps, [0, 0], 0)
        for i, row in enumerate(rows):
            visits = [[{int(x) + 2 * l for x in r[l]} for l in range(2)] for r in row]
            expected = sum(
                exhaustive([v[l] for v in visits], caps[l], True) for l in range(2)
            )
            assert samples[i, 0].sum() == expected
            assert samples[i, 1].sum() == exhaustive(
                [v for step in visits for v in step], sum(caps), True
            )
            # Cache choices and misses of the online policies cannot depend on the last grant.
            prefix = (i // 4) * 4
            assert np.array_equal(samples[i, 2:, :2], samples[prefix, 2:, :2])
            cases += 1
    multi = np.array(
        [[[[0, 0, 1], [0, 1, 1]], [[0, 1, 2], [1, 2, 2]], [[2, 0, 0], [0, 2, 1]]]]
    )
    fixed = np.array([[True, False, False], [False, False, True]])
    a = replay(work, multi, fixed, [1, 0], [0, 0], 0)[0]
    req = [
        [{int(x) + 3 * l for x in event[l] if not fixed[l, x]} for l in range(2)]
        for event in multi[0]
    ]
    assert a[1].sum() == exhaustive([r for event in req for r in event], 1, True)
    assert np.array_equal(a[2:, 0], [[1, 2], [1, 2]])
    return cases + 1


def spread(xs):
    return dict(
        min=float(np.min(xs)), median=float(np.median(xs)), max=float(np.max(xs))
    )


def run():
    frame_path = SHORT / "c4-q8-registered-resident/occupied-context.json"
    layout_path = SHORT / "c4-q8-host-packs/weight-layout.json"
    fixture = SHORT / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    ledger_path = SHORT / "c4-shard-backing/control/range-ledger.json"
    frame, layout = read(frame_path), read(layout_path)
    assert frame["checkpoint"] == layout["checkpoint"]
    ref = read(SHORT / "device-read-bandwidth/weight-footprint.json")["source_sha256"]
    for path in (fixture, ledger_path, HEADERS / "config.json"):
        assert digest(path) == ref[path.name]
    widths = np.array(layout["expert_bytes_by_layer"])
    groups, count = geometries(widths, read(ledger_path))
    config = read(HEADERS / "config.json")["text_config"]
    local = np.isin(np.arange(48), config["local_layer_ids"])
    shared = np.array(layout["shared_bytes_by_layer"])
    with np.load(fixture, allow_pickle=False) as source:
        names = source["names"].tolist()
        joint = source["rows"][source["indexes"]].transpose(0, 1, 3, 2, 4)
    assert joint.shape == (33, 63, 48, 4, 8)
    assert np.all(np.diff(np.sort(joint, axis=-1), axis=-1) != 0)
    solo = joint[names.index("synchronous")].transpose(2, 0, 1, 3)
    joint = joint.reshape(33, 63, 48, 32)
    cases = {}
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                HERE / "replay.cpp",
                "-o",
                work / "replay",
            ],
            check=True,
        )
        checked = validate(work)
        for policy, path in POLICIES.items():
            assert digest(path) == frame["sources"][str(path.relative_to(ROOT))]
            settings = read(path)
            fixed = np.zeros((48, 384), dtype=bool)
            for l, ids in enumerate(settings["device_resident_ids"]):
                fixed[l, ids] = True
            for users, histories in ((1, solo), (4, joint)):
                distinct = (
                    np.sum(
                        np.diff(np.sort(histories[:, -30:], axis=-1), axis=-1) != 0,
                        axis=-1,
                    )
                    + 1
                )
                for depth in (256, 262144):
                    frame_case = frame["contexts"][f"c{users}_{depth}"]
                    expected = frame_case["layouts"][policy]
                    caps = (
                        settings["borrowed_decode_cache_slots"][-1]
                        if depth == 256
                        else settings["decode_cache_slots"]
                    )
                    assert sum(caps) == expected["mutable_slots"]
                    budget = int(np.dot(caps, widths))
                    assert budget == sum(
                        int(widths[groups == g][0])
                        * int(np.asarray(caps)[groups == g].sum())
                        for g in range(count)
                    )
                    events = replay(work, histories, fixed, caps, groups, 33)
                    positions = frame_case["occupied_positions"]
                    kv = (
                        np.where(
                            local,
                            sum(
                                min(x, config["sliding_window_size"]) for x in positions
                            ),
                            sum(positions),
                        )
                        * frame["KV_key_and_value_bytes_per_layer_position"]
                    )
                    assert int(kv.sum()) == frame_case["kv_read_bytes"]
                    metrics = {}
                    for idx, name in enumerate(METHODS):
                        host = events[:, idx] * widths
                        sizes = host.sum(axis=2).mean(axis=1) / 1e9
                        rates = []
                        for expert, h2d in zip(distinct, host, strict=True):
                            estimate = price(
                                shared + kv,
                                layout["output_head"]["upper_bytes"],
                                expert * widths,
                                h2d,
                                frame["sustained_device_GB_s"],
                                frame["sustained_registered_link_GB_s"],
                            )
                            rates.append(
                                users * 1000 / estimate["route_before_transfer_mean_ms"]
                            )
                        metrics[name] = dict(
                            host_GB=spread(sizes),
                            layer_local_tok_s=spread(rates),
                            host_GB_by_case=sizes.tolist(),
                            tok_s_by_case=rates,
                        )
                    for group in np.unique(groups):
                        layer_events = events[:, :, :, groups == group]
                        assert np.all(
                            layer_events[:, 1].sum(axis=(1, 2))
                            <= layer_events[:, 0].sum(axis=(1, 2))
                        )
                    for metric in ("host_GB", "layer_local_tok_s"):
                        assert np.allclose(
                            list(metrics["private_oracle"][metric].values()),
                            [
                                expected["offsets"][metric][k]
                                for k in ("min", "median", "max")
                            ],
                            rtol=0,
                            atol=1e-8,
                        )
                    cases[f"{policy}_c{users}_{depth}"] = dict(
                        slot_payload_bytes=budget,
                        mutable_slots=sum(caps),
                        metrics=metrics,
                    )
    return dict(
        checkpoint=frame["checkpoint"],
        geometry_classes=count,
        class_by_layer=groups.tolist(),
        c4_offsets=names,
        c1_cases=list(range(4)),
        oracle_exhaustive_checks=checked,
        cases=cases,
        source_sha256={
            str(p.relative_to(ROOT)): digest(p)
            for p in (
                fixture,
                ledger_path,
                layout_path,
                frame_path,
                *POLICIES.values(),
                HERE / "study.py",
                HERE / "replay.cpp",
            )
        },
        scope="The late 30 grants of each archive. Online retention starts empty and runs all 63 grants, using decayed per-user votes and recency. Optimum starts late with perfect residency and unrestricted bypass. Pooling changes ownership only among identical twelve-plane geometries; temporary staging and allocator costs are omitted. Occupied lengths are priced using these same short routes.",
    )


if __name__ == "__main__":
    (HERE / "slot-study.json").write_text(json.dumps(run(), indent=2) + "\n")
