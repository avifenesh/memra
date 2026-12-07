"""Isolate the two Q8-key/Q5-value expert cache capacities on identical held-out routes."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np


def replay(repo, fixture, driver, original, base_policy, folder):
    policy = json.loads(base_policy.read_bytes())
    budget = json.loads((folder / "budget.json").read_bytes())
    known = json.loads(original.read_bytes())
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == known["fixture_sha256"]
    assert (
        known["policy_sha256"]
        == budget["policy_sha256"]
        == hashlib.sha256(base_policy.read_bytes()).hexdigest()
    )
    assert hashlib.sha256(driver.read_bytes()).hexdigest() == known["comparator_sha256"]
    candidate = json.loads((folder / "policy.json").read_bytes())
    assert candidate["device_resident_ids"] == policy["device_resident_ids"]
    with np.load(fixture, allow_pickle=False) as sample:
        names = sample["names"].tolist()
        routes = sample["rows"][sample["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u4")
        sizes = sample["host_bytes"]
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for file, expected in known["production_source_sha256"].items():
            src = repo / "crates/memra-engine/src/inkling2_gpu" / file
            assert hashlib.sha256(src.read_bytes()).hexdigest() == expected
            shutil.copyfile(src, work / file)
        shutil.copyfile(driver, work / "main.rs")
        subprocess.run(["rustc", "--edition=2024", "-O", work / "main.rs", "-o", work / "replay"], check=True)
        routes.tofile(work / "routes")
        sizes.tofile(work / "sizes")
        for arm, layout in (("k8v5", policy), ("restored_k8v5", candidate)):
            slots = budget["fresh_monotonic_context"][arm]["820"]["eligible_slots"]
            (tier,) = [
                t
                for t in [layout["decode_cache_slots"], *layout["borrowed_decode_cache_slots"]]
                if sum(t) == slots
            ]
            np.asarray(tier, dtype="<u4").tofile(work / "slots")
            subprocess.run(
                [work / "replay", work / "routes", work / "sizes", work / "slots", work / "counts"],
                check=True,
            )
            counts = np.fromfile(work / "counts", "<u8").reshape(33, 63, 48, 4)
            results[arm] = dict(
                counts_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),
                slots=slots,
                late=counts[:, 33:, :, :].sum(axis=(1, 2)).tolist(),
                full=counts.sum(axis=(1, 2)).tolist(),
            )
    assert results["restored_k8v5"]["counts_sha256"] == known["counts_sha256"]
    reduction = {}
    for index, name in enumerate(
        ("upload_bytes", "retained_fill_bytes", "decayed_upload_bytes", "decayed_retained_fill_bytes")
    ):
        reduction[name] = {}
        for period, length in (("full", 63), ("late", 30)):
            a, b = [np.array(results[arm][period], dtype="f8")[:, index] for arm in ("k8v5", "restored_k8v5")]
            saved = (a - b) / length
            reduction[name][period] = dict(
                lower_windows=int((b < a).sum()),
                higher_windows=int((b > a).sum()),
                median_paired_reduction=float(np.median(1 - b / a)),
                median_bytes_saved_per_grant=float(np.median(saved)),
            )
    return dict(
        checkpoint=known["checkpoint"],
        fixture_sha256=known["fixture_sha256"],
        windows=names,
        arms=results,
        candidate_policy_sha256=budget["candidate_policy_sha256"],
        paired=reduction,
        scope="Native planner replays 33 overlapping 63-grant windows on frozen Q8/Q8 routes. "
        "Only short-context cache capacity changes. Runtime K8/V5 routing and timings need RTX verification.",
    )


if __name__ == "__main__":
    inputs = list(map(Path, sys.argv[1:]))
    result = replay(*inputs)
    (inputs[-1] / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
