"""Submit once the same checkpoint's measured C4 K8/V5 control is available."""

import fcntl
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kv-c4-k8v5"

def trace_assets():
    inputs = ("activity.cpp", "host_trace.cpp", "trace_now.inc", "check_deferred.cpp",
              "c4_trace_timing.py", "c4_device_activity.py", "c4_driver_profile.py", "kernel_costs.py")
    return {"transfer_trace.py": HERE / "transfer_trace.py",
            **{name: HERE / "cupti" / name for name in inputs}}


def main():
    source = BASE / "kv-serving.json"
    if not source.is_file():
        return
    original = json.loads(source.read_bytes())
    if original.get("phase") != "complete":
        return
    job = json.loads((BASE / "job.json").read_bytes())
    assert original["package_sha256"] == job["package_sha256"]
    assert job["package_sha256"] == "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"
    assert original["concurrency"] == 4 and len(original["arms"]["k8v5"]["rounds"]) == 2
    spec = importlib.util.spec_from_file_location("kv_collector", BASE / "reconcile.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    assets = {name: HERE / name for name in ("run.py", "focused_serving.py", "visit_serving.py", "heldout_http.py", "copy_loop.py")}
    assets["parent-result.json"] = source
    assets["host_gather_profile.py"] = BASE / "cpu-gather/profile.py"
    assets["host-gather.so"] = BASE / "cpu-gather/host-gather.so"
    assets["host-gather-fixture.json"] = BASE / "c4-host-gather.json"
    assets.update(trace_assets())
    collector.reconcile_lane(HERE, assets, "c4-retained", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
