"""Price fixed-slot four-user retention policies and bound the remaining upload opportunity."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from oracle import min_reads, self_check

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replay(repo, fixture, previous):
    original = json.loads(previous.read_bytes())
    with np.load(fixture, allow_pickle=False) as data:
        names = data["names"].tolist()
        routes = data["rows"][data["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u4")
        sizes, capacities = data["host_bytes"], data["slots"]
    assert len(set(names)) == len(names) == 33 and routes.shape == (33, 63, 48, 4, 8)
    assert sum(map(int, capacities)) == 426
    native = repo / "crates/memra-engine/src/inkling2_gpu"
    production = dict(original["production_source_sha256"])
    production["decode_visits.rs"] = (
        "404c69ce4d9d385f79ef1d2003ddfd34ab3a453d74cb19695463b8803d435260"
    )
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for name in ("decode_slots.rs", "decode_visits.rs"):
            assert digest((native / name).read_bytes()) == production[name]
            shutil.copyfile(native / name, work / name)
        shutil.copyfile(HERE / "retention.rs", work / "main.rs")
        subprocess.run(
            ["rustc", "--edition=2024", "-O", work / "main.rs", "-o", work / "replay"],
            check=True,
        )
        routes.tofile(work / "routes")
        sizes.tofile(work / "costs")
        capacities.tofile(work / "slots")
        subprocess.run(
            [
                work / "replay",
                work / "routes",
                work / "costs",
                work / "slots",
                work / "counts",
            ],
            check=True,
        )
        counts = np.fromfile(work / "counts", "<u8").reshape(33, 63, 48, 4)
    assert np.array_equal(counts[:, :11, :, 0], counts[:, :11, :, 2])
    assert np.array_equal(counts[:, :11, :, 1], counts[:, :11, :, 3])
    checked = self_check()
    cases = {}
    for i, name in enumerate(names):
        assert (
            digest(routes[i].tobytes()) == original["offsets"][name]["selected_sha256"]
        )
        native_all = counts[i, :, :, 0].sum(axis=0)
        native_late = counts[i, 33:, :, 0].sum(axis=0)
        candidate_all = counts[i, :, :, 2].sum(axis=0)
        candidate_late = counts[i, 33:, :, 2].sum(axis=0)
        control = original["arms"]["77"]["cases"][name]
        assert int(native_all.sum()) == control["decode_bytes"]
        assert int(native_late.sum()) == control["late_bytes"]
        assert int(counts[i, 33:, :, 1].sum()) == control["late_retained_bytes"]
        cold_floor = []
        late_floor = []
        for layer, cost in enumerate(sizes):
            unique = np.unique(cost[cost > 0])
            assert len(unique) <= 1
            width = int(unique[0]) if len(unique) else 0
            requests = [
                {int(expert) for expert in row.ravel() if cost[expert]}
                for row in routes[i, :, layer]
            ]
            cold_floor.append(width * min_reads(requests, int(capacities[layer])))
            late_floor.append(
                width * min_reads(requests[33:], int(capacities[layer]), warm=True)
            )
        assert np.all(np.asarray(cold_floor) <= np.minimum(native_all, candidate_all))
        assert np.all(np.asarray(late_floor) <= np.minimum(native_late, candidate_late))
        cases[name] = dict(
            native_full=int(native_all.sum()),
            native_late=int(native_late.sum()),
            decayed_full=int(candidate_all.sum()),
            decayed_late=int(candidate_late.sum()),
            native_late_slot_fills=int(counts[i, 33:, :, 1].sum()),
            decayed_late_slot_fills=int(counts[i, 33:, :, 3].sum()),
            cold_full_floor=sum(cold_floor),
            ideal_warm_late_floor=sum(late_floor),
            full_floor_by_layer=cold_floor,
            native_full_by_layer=native_all.tolist(),
        )

    def paired(arm, native):
        change = np.array([1 - case[arm] / case[native] for case in cases.values()])
        return dict(
            lower=int((change > 0).sum()),
            equal=int((change == 0).sum()),
            higher=int((change < 0).sum()),
            minimum=float(change.min()),
            median=float(np.median(change)),
            maximum=float(change.max()),
        )

    return dict(
        checkpoint=original["checkpoint"],
        policy_sha256=original["arms"]["77"]["policy_sha256"],
        fixture_sha256=digest(fixture.read_bytes()),
        prior_replay_sha256=digest(previous.read_bytes()),
        comparator_sha256=digest((HERE / "retention.rs").read_bytes()),
        counts_sha256=digest(counts.tobytes()),
        production_source_sha256={
            k: production[k] for k in ("decode_slots.rs", "decode_visits.rs")
        },
        oracle_small_cases=checked,
        concurrency=4,
        donor_slots=77,
        total_layer_slots=int(capacities.sum()),
        steps=63,
        late_steps=30,
        cohort=original["cohort"],
        paired_reduction=dict(
            decayed_full=paired("decayed_full", "native_full"),
            decayed_late=paired("decayed_late", "native_late"),
            ideal_cold_full=paired("cold_full_floor", "native_full"),
            ideal_warm_late=paired("ideal_warm_late_floor", "native_late"),
        ),
        scope="CPU replay of unique host expert upload bytes on frozen Q8 routes. Each window starts with empty mutable slots. The candidate decays scores by 7/8 per grant and uses only current and earlier grants. Both methods protect active hits using production code. The cold offline floor grants perfect knowledge, free bypass and eviction within a grant. The late floor additionally permits a perfect warm start. The 33 windows overlap. K8/V5 route effects, latency and quality require GPU measurements.",
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "fixture", "previous", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = replay(args.repo, args.fixture, args.previous)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["paired_reduction"], indent=2))
