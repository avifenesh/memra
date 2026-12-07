"""Submit and collect one authenticated four-mode expert-product trial."""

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
    collector = module("product_collector", BASE / "reconcile.py")
    launcher = module("product_launcher", HERE / "run.py")
    pinned = SHORT / "c4-q8-pinned-retained"
    report = pinned / "c4-transfer.json"
    prior = read(report)
    assert prior["package_sha256"] == launcher.PINNED == collector.sha(pinned / "files.json")
    assert prior["phase"] == "complete" and prior["measured_quality_preserved"]
    assert read(pinned / "http-verification.json")["package_sha256"] == launcher.PINNED
    build = read(HERE / "cache-build.json")
    proof = read(HERE / "protocol-check.json")
    assert build["parent_commit"] == prior["build"]["native_commit"]
    assert build["baseline_binary_sha256"] == prior["build"]["binary_sha256"]
    for filename, key in (("native.patch", "source_patch_sha256"), ("visit-retention.native", "binary_sha256"),
                          ("build.log", "build_log_sha256"), ("tests.log", "test_log_sha256"),
                          ("protocol.log", "native_protocol_test_sha256"), ("activity.cpp", "trace_source_sha256")):
        assert collector.sha(HERE / filename) == build[key]
    for filename, key in (("focused_serving.py", "driver_sha256"), ("heldout_http.py", "http_sha256"),
                          ("run.py", "launcher_sha256")):
        assert collector.sha(HERE / filename) == proof[key]
    assert proof["full_width_late_grants"] == 360 and proof["negative_cases"] == 5 and proof["shape_windows"] == 8
    assert proof["rejected_changed_low_confidence_head"] and proof["rejected_changed_natural_answer"]
    assets = {name: HERE / name for name in ("focused_serving.py", "heldout_http.py", "run.py", "activity.cpp",
                                             "cache-build.json", "visit-retention.native")}
    assets["pinned-result.json"] = report
    collector.reconcile_lane(HERE, assets, "c4-products", "c4-error")
    progress = HERE / "c4-products.json"
    if progress.is_file():
        current = read(progress)
        ready = any(current["trials"].get(after, {}).get("phase") == "complete" and
                    not (HERE / f"{before}-{after}-verified.json").is_file() for before, after in current["timed_pairs"])
        if ready:
            sys.path.insert(0, str(SHORT / "c4-q8-grouped-retained"))
            from collect_pairs import main as collect_http
            collect_http(HERE, "c4-products.json")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
