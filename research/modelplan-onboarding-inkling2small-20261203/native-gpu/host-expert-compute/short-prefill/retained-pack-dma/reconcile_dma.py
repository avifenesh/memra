import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    collector = module("dma_collector", BASE / "reconcile.py")
    summary = SHORT / "retained-host-packs/paired-scatter/summary.json"
    proof = json.loads(summary.read_bytes())
    for cohort in ("synchronous", "staggered"):
        arm = proof["paired"][cohort]["arena_scatter"]
        assert len(arm["paired_ms_saved"]) == 4 and min(arm["paired_ms_saved"]) > 0
    build = json.loads((HERE / "cpu-build.json").read_bytes())
    assert build["source_sha256"] == collector.sha(HERE / "probe.cpp")
    assets = {n: HERE / n for n in ("probe.cpp", "run.py", "cpu-build.json")}
    assets["cpu-selection.json"] = summary
    collector.reconcile_lane(HERE, assets, "dma-report", "dma-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
