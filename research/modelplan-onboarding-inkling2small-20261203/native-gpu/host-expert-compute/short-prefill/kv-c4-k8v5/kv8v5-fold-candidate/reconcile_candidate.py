"""Run the matched Q5 operator crossover after the primary C4 load has begun."""

import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
C4 = HERE.parent


def main():
    serving = C4 / "kv-serving.json"
    build = HERE / "build.json"
    profile = C4 / "kv8v5-fold-profile/job.json"
    if not all(path.is_file() for path in (serving, build, profile)):
        return
    primary = json.loads(serving.read_bytes())
    assert primary["concurrency"] == 4 and primary["package_sha256"] == json.loads((C4 / "job.json").read_bytes())["package_sha256"]
    evidence = json.loads(build.read_bytes())
    expected = evidence["library_sha256"]
    paths = {name: HERE / name for name in ("control.so", "candidate.so", "run.py", "build.json", "q5-fold.patch")}
    for arm in ("control", "candidate"):
        assert hashlib.sha256(paths[arm + ".so"].read_bytes()).hexdigest() == expected[arm]
    assert hashlib.sha256(paths["q5-fold.patch"].read_bytes()).hexdigest() == evidence["patch_sha256"]
    paths["operator-report.json"] = C4 / "kv8v5-operator/operator-report.json"
    spec = importlib.util.spec_from_file_location("c4_collector", C4 / "reconcile.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    collector.reconcile_lane(HERE, paths, "operator-report", "operator-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
