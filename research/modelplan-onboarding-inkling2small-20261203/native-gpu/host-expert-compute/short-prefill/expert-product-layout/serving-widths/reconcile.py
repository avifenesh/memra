"""Collect the independent CPU receipts, run the kernel pilot, and bind live ranks when available."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHORT = HERE.parents[1]
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def read(p):
    return json.loads(p.read_bytes())


def advance():
    collector = module("physical_decoding_collector", BASE / "reconcile.py")
    proof = HERE / "pilot-cpu.json"
    if not proof.exists():
        remote = "bench-runs/memra-inkling2-small/kv-precision/expert-product-layout/serving-widths/pilot-cpu.json"
        check = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                "linux",
                "test",
                "-s",
                remote,
            ],
            timeout=14,
        )
        if check.returncode == 1:
            return
        check.check_returncode()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            file = Path(tmp) / proof.name
            subprocess.run(
                ["rsync", "-a", "linux:" + remote, str(file)], check=True, timeout=25
            )
            assert read(file)["plan_sha256"] == collector.sha(HERE / "pilot-plan.json")
            file.replace(proof)
    cpu = read(proof)
    plan = read(HERE / "pilot-plan.json")
    native = read(HERE / "native-check.json")
    assert cpu["checkpoint"] == plan["checkpoint"] and cpu[
        "plan_sha256"
    ] == collector.sha(HERE / "pilot-plan.json")
    assert len(cpu["cases"]) == len(plan["cases"]) == 6
    for row in plan["cases"]:
        case = cpu["cases"][f"layer{row['layer']}-position{row['position']}"]
        assert (
            case["width"] == len(row["route_ids"])
            and case["experts"] == len(row["expert_ids"])
            and case["bits"] == row["bits"] == 3
        )
    for k, h in native["source_sha256"].items():
        assert h == collector.sha(
            (HERE if k in ("probe.cu", "mul1.cuh") else HERE.parent) / k
        )
    assert (
        collector.sha(HERE / "mul1-fp16.bin")
        == read(HERE / "protocol-check.json")["qualified_table_sha256"]
    )
    assets = {
        k: HERE / k
        for k in (
            "probe.cu",
            "mul1.cuh",
            "mul1-fp16.bin",
            "pilot-plan.json",
            "pilot-cpu.json",
            "run.py",
        )
    }
    assets.update(
        {k: HERE.parent / k for k in ("layout_native.cu", "packed_tile_index.cuh")}
    )
    assets["layout_timings.py"] = HERE.parent / "routed-probe/run.py"
    assets["materialize.py"] = HERE.parent / "routed-probe/materialize.py"
    assets.update(
        {
            k: SHORT / "kv-c4-k8v5/extent-backing" / k
            for k in ("qualify_overlay.py", "study.py")
        }
    )
    collector.reconcile_lane(HERE, assets, "mul1-products", "mul1-error")


def bind_when_available():
    folder = SHORT / "c4-q8-host-packs"
    archive = folder / "expert-routes.json.gz"
    dest = HERE / "winner-routes.json"
    if (
        archive.exists()
        and read(folder / "c4-host-packs.json").get("phase") == "complete"
        and not dest.exists()
    ):
        python = Path.home() / ".local/share/uv/tools/mlx-lm/bin/python"
        subprocess.run([python, HERE / "bind_routes.py"], check=True, timeout=100)
    if (
        dest.exists()
        and read(dest)["cases"]
        and not (HERE.parent / "routed-probe/real-plan.json").exists()
    ):
        subprocess.run(
            [
                Path.home() / ".local/share/uv/tools/mlx-lm/bin/python",
                HERE.parent / "routed-probe/plan.py",
                "live",
            ],
            check=True,
            timeout=35,
        )


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        advance()
        bind_when_available()
