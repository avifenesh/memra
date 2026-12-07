"""Collect the resident-first serving trial on the sponsored RTX."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def read(path):
    return json.loads(path.read_bytes())


def main():
    collector = module("resident_collector", BASE / "reconcile.py")
    launcher = module("resident_launcher", HERE / "run.py")
    pinned = SHORT / "c4-q8-pinned-retained"
    baseline = pinned / "c4-transfer.json"
    assert read(baseline)["package_sha256"] == launcher.PINNED == collector.sha(pinned / "files.json")
    assert read(baseline)["phase"] == "complete" and read(baseline)["measured_quality_preserved"]
    parent = SHORT / "c4-q8-grouped-retained/cache-build.json"
    build, proof = read(HERE / "cache-build.json"), read(HERE / "protocol-check.json")
    assert read(parent)["native_commit"] == build["parent_commit"]
    assert read(parent)["binary_sha256"] == build["baseline_binary_sha256"]
    for name, field in (("visit-retention.native","binary_sha256"), ("native.patch","source_patch_sha256"),
                        ("tests.log","test_log_sha256"), ("protocol.log","native_protocol_test_sha256"),
                        ("build.log","build_log_sha256")):
        assert collector.sha(HERE / name) == build[field]
    for name, field in (("focused_serving.py","driver_sha256"), ("heldout_http.py","http_sha256"), ("run.py","launcher_sha256")):
        assert collector.sha(HERE / name) == proof[field]
    assert proof["native_requests"] == {"pinned":189, "resident_first":189}
    assert proof["measured_full_width_grants"] == 120 and proof["negative_cases"] == 5
    assert proof["rejected_changed_uncertain_head"] and proof["rejected_changed_natural_answer"]
    assets = {name:HERE/name for name in ("focused_serving.py","heldout_http.py","run.py","cache-build.json","visit-retention.native")}
    assets.update({"pinned-result.json":baseline, "parent-build.json":parent})
    collector.reconcile_lane(HERE, assets, "c4-resident-first", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
