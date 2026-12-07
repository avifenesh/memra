"""Submit and collect the load-bracketed residency trial on the sponsored RTX."""

import fcntl
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    pinned = SHORT / "c4-q8-pinned-retained"
    ref = pinned / "c4-transfer.json"
    baseline = json.loads(ref.read_bytes())
    launcher = module("residency_launch", HERE / "run.py")
    collector = module("residency_collect", BASE / "reconcile.py")
    assert (
        baseline["package_sha256"]
        == launcher.PINNED
        == collector.sha(pinned / "files.json")
    )
    assert baseline["phase"] == "complete" and baseline["measured_quality_preserved"]
    inputs = HERE / "static"
    proof = json.loads((inputs / "stage-check.json").read_bytes())
    study = json.loads((inputs / "static.json").read_bytes())
    choice = study["arms"]["mean_4GiB"]
    assert (
        proof["study_sha256"] == collector.sha(inputs / "static.json")
        and choice["positive_net_cases"] == 33
    )
    assert (
        proof["native_policy_sha256"]
        == choice["native_policy_sha256"]
        == collector.sha(inputs / "mean_4GiB-policy.json")
    )
    assert proof["candidate_placement_sha256"] == collector.sha(
        inputs / "staged-placement.json"
    ) and proof["candidate_stages_sha256"] == collector.sha(
        inputs / "extent-stages.json"
    )
    assert (
        choice["device_budget_delta"] == 0
        and choice["max_slots"] == 765
        and proof["file_overlay_experts"] == 443
    )
    assets = {
        "run.py": HERE / "run.py",
        "focused_serving.py": HERE / "focused_serving.py",
        "pinned_serving.py": pinned / "focused_serving.py",
        "pinned-result.json": ref,
        "candidate-policy.json": inputs / "mean_4GiB-policy.json",
        "candidate-placement.json": inputs / "staged-placement.json",
        "candidate-stages.json": inputs / "extent-stages.json",
        "candidate-stage-check.json": inputs / "stage-check.json",
    }
    collector.reconcile_lane(HERE, assets, "c4-residency", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
