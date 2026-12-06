"""Reproduce held-out native traffic from the published policies and compact route fixture."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from fit import compare, curves, hindsight, read, sha


def verify(repo, directory, jobs):
    evidence = directory.parent / "cache-retention"
    fixture = evidence / "c4-retention-routes.npz"
    policy = read(directory / "fit.json")
    report = read(directory / "heldout.json")
    assert sha(directory / "fit.py") == policy["fit_sha256"]
    assert sha(directory / "fit.json") == report["fit_sha256"]
    assert sha(fixture) == report["fixture_sha256"]
    assert (
        sha(evidence / "c4-native-retention-report.json") == report["reference_sha256"]
    )
    assert sha(evidence / "retention.rs") == policy["replay_sha256"]
    with np.load(fixture, allow_pickle=False) as f:
        layout = f["host_bytes"]
        stock_final = f["slots"].astype(np.int64)
        assert f["names"].tolist() == report["windows"]
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u4")
    base = np.array(policy["base_slots"])
    widths = layout.max(axis=1).astype(np.int64)
    donors = np.array(policy["donor_layers"])
    assert np.array_equal(np.sort(donors), np.arange(48)) and np.array_equal(
        widths[donors], widths
    )
    permuted = np.array(policy["borrowed_decode_cache_slots"])
    free = np.array(policy["free_borrowed_decode_cache_slots"])
    stock = base + (permuted - base)[:, np.argsort(donors)]
    assert np.array_equal(stock[-1], stock_final)
    for tiers in (stock, permuted, free):
        increments = np.diff(np.vstack((base, tiers)), axis=0)
        assert np.all(increments >= 0) and np.all(tiers[-1] <= (layout > 0).sum(axis=1))
        assert np.array_equal(tiers.sum(axis=1), policy["tier_slot_counts"])
        assert np.array_equal(increments @ widths, policy["tier_increment_bytes"])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copyfile(evidence / "retention.rs", work / "main.rs")
        for name in ("decode_slots.rs", "decode_visits.rs"):
            source = f"{policy['native_revision']}:crates/memra-engine/src/inkling2_gpu/{name}"
            (work / name).write_bytes(
                subprocess.check_output(["git", "-C", repo, "show", source])
            )
            assert sha(work / name) == policy["native_source_sha256"][name]
        subprocess.run(
            ["rustc", "-O", "--edition=2024", work / "main.rs", "-o", work / "replay"],
            check=True,
        )
        data = curves(
            work, routes, layout, range(policy["capacity_curve_max"] + 1), jobs
        )
    for index, old in enumerate(stock):
        before, allocated, summary = compare(data, old, permuted[index])
        _, unconstrained, free_summary = compare(data, old, free[index])
        assert report["tiers"][index] == {
            "slots": int(old.sum()),
            "summary": summary,
            "free_summary": free_summary,
        }
    assert before.tolist() == report["final_baseline_bytes"]
    assert allocated.tolist() == report["final_candidate_bytes"]
    assert unconstrained.tolist() == report["final_free_candidate_bytes"]
    assert hindsight(data, stock[-1], widths, base) == report["final_hindsight_best"]
    print(
        f"Verified {len(stock)} tiers, {len(routes)} route windows, both native schedules and hindsight bounds."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    verify(args.repo, Path(__file__).resolve().parent, args.jobs)
