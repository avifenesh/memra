"""Submit the paired singleton copy trial after the qualified solo profile has returned."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    launcher = SHORT / "c1-q8-router/run.py"
    collector = module("solo_collector", BASE / "reconcile.py")
    shared = module("solo_launcher", launcher)
    sealed = json.loads((HERE / "first-package/files.json").read_bytes())
    assert collector.sha(HERE / "first-package/files.json") == shared.SOLO
    assert sealed["focused_serving.py"] == collector.sha(HERE / "focused_serving.py")
    proof = json.loads((HERE / "protocol-check.json").read_bytes())
    assert proof["driver_sha256"] == sealed["focused_serving.py"] and proof["forced_heads"] == 28
    assets = {"run.py": launcher, "focused_serving.py": HERE / "focused_serving.py",
              "cache_control.py": BASE / "focused_serving.py"}
    assert collector.sha(assets["cache_control.py"]) == json.loads((SHORT / "c4-q8-pinned-retained/files.json").read_bytes())["cache_control.py"]
    collector.reconcile_lane(HERE, assets, "c1-trace", "c4-error")

if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
