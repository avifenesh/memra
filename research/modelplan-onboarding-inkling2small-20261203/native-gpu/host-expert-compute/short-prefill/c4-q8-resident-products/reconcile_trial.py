"""Run or collect the qualified resident-first product crossover behind the RTX lease."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module
from plan_trial import read, sha


def main():
    checks = read(HERE / "protocol-check.json")
    assert (
        all(sha(HERE / n) == h for n, h in checks["source_sha256"].items())
        and checks["rejected_mutations"] == 4
    )
    winner = SHORT / "c4-q8-joint-resident"
    spec = read(HERE / "winner-control.json")
    assert (
        sha(winner / "visit-retention.native") == spec["binary_sha256"]
        and sha(winner / "c4-joint-resident.json") == spec["report_sha256"]
    )
    collector = module("qualified_product_collector", BASE / "reconcile.py")
    assets = {
        name: HERE / name
        for name in (
            "run.py",
            "focused_serving.py",
            "heldout_http.py",
            "product_profile.py",
            "winner-control.json",
        )
    }
    collector.reconcile_lane(HERE, assets, "c4-resident-products", "c4-error")
    if (HERE / "c4-resident-products.json").is_file() and not (
        HERE / "resident_first-shared_fused-verified.json"
    ).exists():
        sys.path.insert(0, str(SHORT / "c4-q8-grouped-retained"))
        from collect_pairs import main as collect

        collect(HERE, "c4-resident-products.json")


if __name__ == "__main__":
    with (HERE / "trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        main()
