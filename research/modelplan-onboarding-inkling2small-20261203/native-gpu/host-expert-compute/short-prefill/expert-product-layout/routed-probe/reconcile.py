"""Collect the independent weight proof and schedule the representative 32-pair operator."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module

REMOTE = "bench-runs/memra-inkling2-small/kv-precision/expert-product-layout/routed-probe/archived-cpu.json"


def read(path):
    return json.loads(path.read_bytes())


def run():
    collector = module("physical_product_collector", BASE / "reconcile.py")
    plan_path = HERE / "archive-plan.json"
    plan = read(plan_path)
    proof = HERE / "archived-cpu.json"
    if not proof.exists():
        exists = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                "linux",
                "test",
                "-s",
                REMOTE,
            ],
            timeout=12,
        )
        if exists.returncode == 1:
            return
        exists.check_returncode()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            fetched = Path(tmp) / proof.name
            subprocess.run(
                ["rsync", "-a", "linux:" + REMOTE, str(fetched)], check=True, timeout=25
            )
            assert read(fetched)["plan_sha256"] == collector.sha(plan_path)
            fetched.replace(proof)
    cert = read(proof)
    assert (
        cert["plan_sha256"] == collector.sha(plan_path)
        and cert["checkpoint"] == plan["checkpoint"]
    )
    assert (
        cert["signed_wire_bytes"] == plan["signed_wire_bytes"]
        and cert["source_payload_bytes"] == plan["source_payload_bytes"]
    )
    for c in plan["cases"]:
        row = cert["cases"][f"layer{c['layer']}-position{c['position']}"]
        assert (
            row["width"] == 32
            and row["experts"] == len(c["expert_ids"])
            and len(row["transformed"]) == 6 * row["experts"]
        )
        assert row["bytes"] == sum(f["hi"] - f["lo"] for f in c["fields"])
    native = read(HERE / "native-check.json")
    assert (
        collector.sha(HERE / "probe.cu") == native["source_sha256"]
        and collector.sha(HERE / "compiler.log") == native["compiler_log_sha256"]
    )
    source = SHORT / "kv-c4-k8v5/extent-backing"
    assets = {
        k: HERE / k
        for k in (
            "run.py",
            "probe.cu",
            "materialize.py",
            "archive-plan.json",
            "archived-cpu.json",
        )
    }
    assets.update(
        {k: HERE.parent / k for k in ("layout_native.cu", "packed_tile_index.cuh")}
    )
    assets.update({k: source / k for k in ("qualify_overlay.py", "study.py")})
    collector.reconcile_lane(HERE, assets, "routed-products", "product-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        run()
