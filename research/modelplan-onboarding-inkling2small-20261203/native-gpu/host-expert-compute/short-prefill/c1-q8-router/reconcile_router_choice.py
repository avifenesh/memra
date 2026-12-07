"""Submit and collect the authenticated solo top-eight router crossover."""

import fcntl
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    launcher = module("router_launcher", HERE / "run.py")
    ref = read(SHORT / "c4-q8-scaling/c4-cold-experts.json")
    build = read(HERE / "cache-build.json")
    proof = read(HERE / "protocol-check.json")
    solo = SHORT / "c1-q8-segmented"
    assert sha(solo / "files.json") == launcher.SOLO == read(solo / "job.json")["package_sha256"]
    assert read(solo / "files.json")["solo-reference.json"] == sha(SHORT / "c4-q8-scaling/c4-cold-experts.json")
    original = ref["build"]
    assert (build["parent_commit"], build["baseline_binary_sha256"]) == (original["native_commit"], original["binary_sha256"])
    assert build["binary_sha256"] == sha(HERE / "visit-retention.native")
    for filename, key in (("native.patch", "source_patch_sha256"), ("tests.log", "test_log_sha256"),
                          ("protocol.log", "native_protocol_test_sha256"), ("build.log", "build_log_sha256")):
        assert sha(HERE / filename) == build[key]
    assert proof["driver_sha256"] == sha(HERE / "focused_serving.py")
    assert proof["shared_solo_driver_sha256"] == sha(solo / "focused_serving.py")
    assert proof["scaling_driver_sha256"] == sha(SHORT / "c4-q8-scaling/focused_serving.py")
    assert proof["rejected_wrong_selector"] and proof["changed_work_detected"]
    assert (proof["matched_gpu_markers"], proof["replayed_sessions"], proof["timed_late_tokens"],
            proof["forced_heads"], proof["full_vocabulary"]) == (8, 16, 480, 28, 200058)
    assert min(proof["native_append_calls"].values()) == 949
    for filename, source in launcher.overrides(BASE, solo, read(solo / "files.json"), HERE).items():
        if filename in {"run.py", "focused_serving.py", "cache-build.json", "visit-retention.native",
                        "solo_upload_trial.py"}:
            assert filename != "run.py" and source.exists()
    collector = module("router_collector", BASE / "reconcile.py")
    assets = {name: HERE / name for name in ("run.py", "focused_serving.py", "cache-build.json", "visit-retention.native")}
    collector.reconcile_lane(HERE, assets, "c1-trace", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
