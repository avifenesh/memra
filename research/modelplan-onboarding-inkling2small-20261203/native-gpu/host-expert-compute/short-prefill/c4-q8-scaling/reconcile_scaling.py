"""Submit and collect the same-load, same-prompt C1 and C4 study."""

import fcntl
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
BASE = SHORT / "kv-c4-k8v5"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    collector = module("scaling_collector", BASE / "reconcile.py")
    cold = module("cold_assets", SHORT / "c4-cold-expert-backing/reconcile_cold.py")
    parent = json.loads((BASE / "kv-serving.json").read_bytes())
    proof = json.loads((HERE / "protocol-check.json").read_bytes())
    assert proof["cache"] == "q8" and proof["single_steps_checked"] == 1008
    assert proof["driver_sha256"] == collector.sha(HERE / "focused_serving.py")
    assets = cold.assets(parent)
    assets["focused_serving.py"] = HERE / "focused_serving.py"
    collector.reconcile_lane(HERE, assets, "c4-cold-experts", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
