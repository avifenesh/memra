"""Collect the cumulative four-user trial on the sponsored GPU after the CPU checks."""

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
    collector = module("grouped_collector", BASE / "reconcile.py")
    launcher = module("grouped_launcher", HERE / "run.py")
    pinned = SHORT / "c4-q8-pinned-retained"
    residual = SHORT / "c4-q8-residual-projections"
    pinned_result, residual_result = pinned / "c4-transfer.json", residual / "c4-cold-router.json"
    assert read(pinned_result)["package_sha256"] == launcher.PINNED == collector.sha(pinned / "files.json")
    assert read(pinned_result)["measured_quality_preserved"] and read(pinned_result)["phase"] == "complete"
    assert read(residual / "http-verification.json")["report_sha256"] == collector.sha(residual_result)
    previous = read(residual_result)
    assert previous["phase"] == "complete" and previous["quality"]["eight"]["measured_quality_preserved"]
    assert previous["rules"]["six"] == read(pinned_result)["projection_rules"]
    parent_build = SHORT / "c4-q8-expert-products/cache-build.json"
    build, proof = read(HERE / "cache-build.json"), read(HERE / "protocol-check.json")
    assert read(parent_build)["native_commit"] == build["parent_commit"]
    assert read(parent_build)["binary_sha256"] == build["baseline_binary_sha256"]
    for name, field in (("build.log", "build_log_sha256"), ("protocol.log", "native_protocol_test_sha256"),
                        ("tests.log", "test_log_sha256"), ("native.patch", "source_patch_sha256"),
                        ("visit-retention.native", "binary_sha256"), ("retained-dma-test.native", "dma_test_binary_sha256")):
        assert collector.sha(HERE / name) == build[field]
    for name, field in (("focused_serving.py", "driver_sha256"), ("heldout_http.py", "http_sha256"), ("run.py", "launcher_sha256")):
        assert collector.sha(HERE / name) == proof[field]
    assert sum(proof["native_requests"].values()) == 1134 and proof["measured_full_width_grants"] == 360
    assert proof["negative_cases"] == 5 and proof["rejected_changed_uncertain_head"] and proof["rejected_changed_natural_answer"]
    assets = {name: HERE / name for name in ("focused_serving.py", "heldout_http.py", "run.py", "cache-build.json",
                                              "visit-retention.native", "retained-dma-test.native")}
    assets.update({"pinned-result.json": pinned_result, "residual-result.json": residual_result, "parent-build.json": parent_build})
    collector.reconcile_lane(HERE, assets, "c4-grouped-retained", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
