import fcntl
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kv-c4-k8v5"
FIT = BASE / "slot-placement/restored"


def main():
    parent = json.loads((BASE / "kv-serving.json").read_bytes())
    if parent["phase"] != "complete":
        return
    proof = json.loads((FIT / "replay.json").read_bytes())
    budget = json.loads((FIT / "budget.json").read_bytes())
    assert proof["candidate_policy_sha256"] == budget["candidate_policy_sha256"]
    source = importlib.util.spec_from_file_location("kv_collector", BASE / "reconcile.py")
    collector = importlib.util.module_from_spec(source)
    source.loader.exec_module(collector)
    assets = {
        "run.py": HERE.parent / "c4-decayed-retention/run.py",
        "focused_serving.py": HERE / "focused_serving.py",
        "restored-policy.json": FIT / "policy.json",
        "restored-budget.json": FIT / "budget.json",
        "parent-result.json": BASE / "kv-serving.json",
    }
    collector.reconcile_lane(HERE, assets, "c4-restored", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
