"""Run the qualified GPU read probe once, exclusively on the sponsored card."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        collector = module("read_collector", BASE/"reconcile.py")
        proof = json.loads((HERE/"compile-check.json").read_bytes())
        assert proof["source_sha256"] == collector.sha(HERE/"probe.cu")
        collector.reconcile_lane(HERE, {f:HERE/f for f in ("run.py","probe.cu")}, "device-bandwidth", "device-bandwidth-error")
