"""Collect the C4 shard-backing crossover once its K8/V5 baseline receipt is complete."""

import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kv-c4-k8v5"
BASE_PACKAGE = "aa97fb720ca0ede9736c1a01f0e82b65b7be287b4996d8c0ecdf1cceed5b203a"


def files_for(parent):
    receipt = json.loads(parent.read_bytes())
    assert receipt["phase"] == "complete" and receipt["package_sha256"] == BASE_PACKAGE
    assert receipt["concurrency"] == 4 and len(receipt["arms"]["k8v5"]["rounds"]) == 2
    path = HERE / "verified.json"
    physical = json.loads(path.read_bytes())
    assert (
        physical["checkpoint"] == receipt["checkpoint"]
        and physical["policy_sha256"] == receipt["policy_sha256"]
    )
    assert physical["original_placement_sha256"] == receipt["placement_sha256"]
    files = {
        name: HERE / name for name in ("run.py", "focused_serving.py", "late_cpu.py")
    }
    files.update({"parent-result.json": parent, "physical-verification.json": path})
    files["device_preload.py"] = HERE / "device-preload/device_preload.py"
    files["device-preload-plan.json"] = HERE / "device-preload/plan.json"
    files["decode-gather-fixture.json"] = HERE / "decode-gather/fixture.json"
    files["host_gather_profile.py"] = BASE / "cpu-gather/profile.py"
    files["host-gather.so"] = BASE / "cpu-gather/host-gather.so"
    for arm, prefix in (("control", "control"), ("candidate", "host-budget-long")):
        data = physical["arms"][arm]
        folder = HERE / arm
        for name, key in (
            ("placement", "placement_sha256"),
            ("range-ledger", "range_ledger_sha256"),
            ("host-pack-plan", "host_pack_plan_sha256"),
            ("file-home-check", "physical_proof_sha256"),
        ):
            assert (
                hashlib.sha256((folder / (name + ".json")).read_bytes()).hexdigest()
                == data[key]
            )
        qualification = json.loads((folder / "qualification.json").read_bytes())
        assert (
            qualification["policy_sha256"] == physical["policy_sha256"]
            and qualification["placement_sha256"] == data["placement_sha256"]
            and qualification["range_ledger_sha256"] == data["range_ledger_sha256"]
        )
        for kind in ("placement", "qualification", "range-ledger"):
            files[f"{prefix}-{kind}.json"] = folder / (kind + ".json")
        manifest = (
            "control-host-pack-plan.json" if arm == "control" else "host-pack-plan.json"
        )
        files[manifest] = folder / "host-pack-plan.json"
    return files


def main():
    prior = BASE / "kv-serving.json"
    if not (prior.is_file() and (HERE / "verified.json").is_file()):
        return
    if json.loads(prior.read_bytes())["phase"] != "complete":
        return
    assets = files_for(prior)
    spec = importlib.util.spec_from_file_location("kv_collector", BASE / "reconcile.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    collector.reconcile_lane(HERE, assets, "c4-backing", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
