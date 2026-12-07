"""Submit and collect the paired joint-attention, shortlist and retention trial."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
from collect_http import collect

sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def read(path):
    return json.loads(path.read_bytes())


def main():
    if not (HERE / "cache-build.json").exists():
        return
    collector = module("joint_shortlist_collector", BASE / "reconcile.py")
    grouped = SHORT / "c4-q8-grouped-retained"
    joint = grouped / "c4-grouped-retained.json"
    references = {
        "joint-result.json": joint,
        "solo-shortlist.json": SHORT / "c1-q8-router/c1-trace.json",
        "decay-result.json": SHORT / "c4-q8-retention/c4-retention.json",
        "eight-projections.json": SHORT / "c4-q8-residual-projections/c4-cold-router.json",
    }
    parent = read(joint)
    assert parent["quality"]["joint"]["measured_quality_preserved"]
    assert read(grouped / "c4-activity-verified.json")["report_sha256"] == collector.sha(joint)
    for pair in ("six-eight", "eight-grouped", "grouped-joint"):
        verified = read(grouped / f"{pair}-verified.json")
        assert verified["package_sha256"] == parent["package_sha256"]
        assert verified["archive_sha256"] == collector.sha(grouped / f"verified-input-{pair}.tar.gz")
    for report in references.values():
        data = read(report)
        assert data["phase"] == "complete" and data["gpu"] == parent["gpu"] and data["checkpoint"] == parent["checkpoint"]
        if report != joint:
            assert read(report.with_name("http-verification.json"))["report_sha256"] == collector.sha(report)
    build = read(HERE / "cache-build.json")
    assert build["parent_commit"] == parent["build"]["native_commit"]
    assert build["binary_sha256"] == build["digests"]["visit-retention.native"]
    for name, digest in build["digests"].items():
        assert collector.sha(HERE / name) == digest
    proof = read(HERE / "protocol-check.json")
    for name, key in (("run.py", "launcher_sha256"), ("focused_serving.py", "driver_sha256"), ("check_protocol.py", "test_sha256")):
        assert collector.sha(HERE / name) == proof[key]
    http = grouped / "heldout_http.py"
    assert proof["http_sha256"] == collector.sha(http) == read(grouped / "files.json")["heldout_http.py"]
    assert proof["late_four_user_steps"] == 360 and proof["evidence_rejections"] == 6
    assert sum(proof["requests_per_arm"].values()) == 1134
    assert proof["changed_weak_head_rejected"] and proof["changed_answer_path_rejected"]
    assets = {name: HERE / name for name in ("run.py", "focused_serving.py", "visit-retention.native", "cache-build.json")}
    assets.update(references)
    assets["heldout_http.py"] = http
    collector.reconcile_lane(HERE, assets, "c4-joint-shortlist", "c4-error")
    collect(HERE)


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
