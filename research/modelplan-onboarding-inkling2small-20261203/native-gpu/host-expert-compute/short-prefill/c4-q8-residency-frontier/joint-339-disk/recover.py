"""Run the original 339-donor placement using its qualified disk-backed checkpoint pages."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FRONT = HERE.parent
SHORT = FRONT.parent
sys.path.insert(0, str(FRONT / "joint-680"))
from serve import run


def main():
    record = json.loads((HERE / "recovery.json").read_bytes())
    disk = SHORT / "c1-q8-adaptive-residency/disk"
    proof = json.loads((disk / "disk-check.json").read_bytes())
    policy = SHORT / "c4-q8-adaptive-residency/static/mean_4GiB-policy.json"
    assert (
        record["failed_native_policy_sha256"]
        == record["file_backed_native_policy_sha256"]
        == proof["native_policy_sha256"]
    )
    assert (
        record["original_deficit_bytes"] > 0
        and record["estimated_margin_at_same_handoff"] > 0
    )
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        run(lane=HERE, disk=disk, policy=policy, donors=339)


if __name__ == "__main__":
    main()
