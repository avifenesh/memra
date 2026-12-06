"""Submit the four-user whole-expert backing trial once its parent and overlay are verified."""

import fcntl
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
C4 = SHORT / "kv-c4-k8v5"
STUDY = C4 / "extent-backing"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assets(parent):
    verify = read(STUDY / "full-verification.json")
    plan = read(STUDY / "whole.json")
    stage = read(STUDY / "stages.json")
    protocol = read(HERE / "protocol-check.json")
    assert parent["checkpoint"] == plan["checkpoint"] == verify["checkpoint"] == protocol["checkpoint"]
    assert parent["package_sha256"] == read(C4 / "job.json")["package_sha256"] and parent["concurrency"] == 4
    assert verify["policy_sha256"] == sha(STUDY/"whole.json") == stage["policy_sha256"]
    assert verify["native_bound_experts"] == len(plan["disk_backed_experts"]) == 443
    assert verify["checked_weights_bytes"] == plan["overlay_expert_payload_bytes"] and verify["contiguous_weight_span_per_expert"]
    assert stage["placement_sha256"] == sha(HERE / "staged-placement.json")
    assert protocol["driver_sha256"] == sha(HERE / "focused_serving.py")
    assert protocol["changed_late_logit_detected"] and protocol["all_measured_full_width_grants"] == 30
    assert read(STUDY / "sample-handoff.json")["identical_disk_tensor_bytes_after_release"]
    handoff = read(STUDY / "full-handoff.json")
    assert handoff["checked_planes"] == verify["planes"] and handoff["verification_sha256"] == sha(STUDY / "full-verification.json")
    assert handoff["identical_disk_tensor_bytes_after_release"] and handoff["serving_overlay_build"]["shard_sha256"] == verify["shard_sha256"]
    files = {k:HERE/k for k in ("focused_serving.py", "extent_layout.py", "extent-launcher", "staged-placement.json")}
    files.update({
        "run.py": SHORT / "c4-decayed-retention/run.py",
        "file_backing.py": SHORT / "retained-transfer/elastic/file_backing.py",
        "whole_publisher.py": HERE / "whole_publisher.py",
        "late_cpu.py": SHORT / "c4-shard-backing/late_cpu.py",
        "trained-weights.json": STUDY/"whole.json", "expert-ranges.npz": STUDY/"expert-ranges.npz",
        "extent-stages.json": STUDY/"stages.json", "overlay-qualified.json": STUDY/"full-verification.json",
        "expert-policy.json": SHORT / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json",
        "parent-result.json": C4/"kv-serving.json",
    })
    assert sha(files["expert-policy.json"]) == parent["policy_sha256"]
    return files


def main():
    required = (STUDY/"full-verification.json", STUDY/"full-handoff.json", HERE/"protocol-check.json", HERE/"staged-placement.json.gz", C4/"kv-serving.json")
    if not all(path.is_file() for path in required):
        return
    parent = read(C4/"kv-serving.json")
    if parent["phase"] != "complete":
        return
    physical = HERE / "staged-placement.json"
    if not physical.exists():
        data = gzip.decompress((HERE / "staged-placement.json.gz").read_bytes())
        assert hashlib.sha256(data).hexdigest() == read(STUDY / "stages.json")["placement_sha256"]
        temp = physical.with_suffix(".pending")
        temp.write_bytes(data)
        temp.replace(physical)
    spec = importlib.util.spec_from_file_location("c4_collect", C4/"reconcile.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    collector.reconcile_lane(HERE, assets(parent), "c4-cold-experts", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
