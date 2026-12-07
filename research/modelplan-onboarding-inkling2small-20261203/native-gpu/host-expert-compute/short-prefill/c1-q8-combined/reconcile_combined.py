"""Queue or collect the cumulative solo trial after validating the segmented serving evidence."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    collector = module("upload_collector", BASE / "reconcile.py")
    segmented = SHORT / "c1-q8-segmented"
    evidence = json.loads((segmented / "http-verification.json").read_bytes())
    assert evidence["quality"]["exact_heads"] == 28 and evidence["quality"]["exact_uncertain_heads"] == 10
    assert all(r > 1 for r in evidence["paired_speedups"])
    assert all(s["device_calls"][1] < s["device_calls"][0] for s in evidence["markers"])
    assets = {"run.py": HERE / "run.py", "host-budget-launcher": HERE / "host-budget-launcher",
              "focused_serving.py": segmented / "focused_serving.py", "cache_control.py": BASE / "focused_serving.py",
              "verify_uploads.py": segmented / "verify_uploads.py", "shortlist-result.json": SHORT / "c1-q8-router/c1-trace.json"}
    proof = json.loads((HERE / "protocol-check.json").read_bytes())
    for name, identity in proof["asset_sha256"].items():
        assert collector.sha(assets[name]) == identity
    assert set(assets) == set(proof["asset_sha256"])
    collector.reconcile_lane(HERE, assets, "combined", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
