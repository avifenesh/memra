"""Queue the CUDA profile once the four-user serving process has taken the GPU lease."""

import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
C4 = HERE.parent


def main():
    started = C4 / "kv-serving.json"
    parent = C4 / "kv8v5-operator/operator-report.json"
    if not started.is_file() or not parent.is_file():
        return
    serving = json.loads(started.read_bytes())
    assert serving["concurrency"] == 4 and serving["package_sha256"] == json.loads((C4 / "job.json").read_bytes())["package_sha256"]
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == "8fa7b1be49267f0df18cda56fe457a77abca6c196f52da17d2fb4bf4e87a7550"
    spec = importlib.util.spec_from_file_location("c4_collector", C4 / "reconcile.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    collector.reconcile_lane(HERE, {"run.py": HERE / "run.py", "operator-report.json": parent},
                             "operator-report", "operator-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
