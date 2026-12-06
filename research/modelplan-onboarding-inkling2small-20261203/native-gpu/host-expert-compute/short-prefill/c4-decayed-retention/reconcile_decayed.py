"""Queue the native retention test after the fixed-placement C4 baseline and prior transfer experiment."""

import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kv-c4-k8v5"
TRANSFER = HERE.parent / "c4-deferred-retained"
SOURCE = "981bdb4d981a5d104436a23e9e54768017b47522"
BASE_PACKAGE = "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"


def assets():
    prior = BASE / "kv-serving.json"
    build_path = HERE / "cache-build.json"
    if not (
        prior.exists() and (TRANSFER / "job.json").exists() and build_path.exists()
    ):
        return None
    parent = json.loads(prior.read_bytes())
    if parent["phase"] != "complete":
        return None
    assert parent["concurrency"] == 4 and parent["package_sha256"] == BASE_PACKAGE
    assert len(parent["arms"]["k8v5"]["rounds"]) == 2
    build = json.loads(build_path.read_bytes())
    binary = HERE / "visit-retention.native"
    assert (
        build["native_commit"] == SOURCE
        and build["binary_sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    )
    return {
        "run.py": HERE / "run.py",
        "focused_serving.py": HERE / "focused_serving.py",
        "visit_serving.py": TRANSFER / "visit_serving.py",
        "heldout_http.py": HERE / "heldout_http.py",
        "parent-result.json": prior,
        "cache-build.json": build_path,
        "visit-retention.native": binary,
    }


def main():
    files = assets()
    if files is None:
        return
    spec = importlib.util.spec_from_file_location("kv_collector", BASE / "reconcile.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    collector.reconcile_lane(HERE, files, "c4-retention", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
