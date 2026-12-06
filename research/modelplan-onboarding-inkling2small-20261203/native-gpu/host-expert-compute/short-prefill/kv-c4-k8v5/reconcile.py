"""Submit sealed KV experiments and collect their receipts on the seven-minute wake."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wide-decode"))
from reconcile import guest_rows, resume, save, submit


COMMIT = "a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e"
CONTROL = "93456bca3ede3bfd69cc7410b8aabeda319a964bc4c63647e7e0bec6a72318af"
REMOTE = "bench-runs/memra-inkling2-small/kv-precision/"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def native_ready():
    if (HERE / "cache-build.json").exists():
        return True
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "linux"]
    check = subprocess.run([*ssh, "test", "-s", REMOTE + "kv-three.commit"], timeout=10)
    if check.returncode == 1:
        return False
    check.check_returncode()
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        local = Path(folder)
        for file in ("kv-three.native", "engine-three-tests.log", "kv-three.commit"):
            subprocess.run(["scp", "-q", "linux:" + REMOTE + file, str(local / file)], check=True, timeout=45)
        assert (local / "kv-three.commit").read_text().strip() == COMMIT
        test_log = local / "engine-three-tests.log"
        result = re.search(r"test result: ok\. ([1-9]\d*) passed; 0 failed;[^\n]+", test_log.read_text())
        assert result and "asymmetric" in test_log.read_text()
        binary = local / "kv-three.native"
        remote_digest = subprocess.check_output([*ssh, "sha256sum", REMOTE + binary.name], text=True, timeout=15).split()[0]
        assert sha(binary) == remote_digest and b"k8_v5_group32_f16_scale" in binary.read_bytes()
        binary.replace(HERE / "visit-retention.native")
        test_log.replace(HERE / "engine-three-tests.log")
        save(HERE, "cache-build", dict(native_commit=COMMIT, binary_sha256=remote_digest,
                                      control_package_sha256=CONTROL, engine_tests=result.group(),
                                      test_log_sha256=sha(HERE / "engine-three-tests.log")))
    return True


def reconcile_lane(directory, assets, report, error):
    if not (directory / "job.json").is_file():
        submit(directory, tuple(assets), assets)
    job = json.loads((directory / "job.json").read_bytes())
    existing = directory / (report + ".json")
    if existing.is_file() and json.loads(existing.read_bytes()).get("phase") == "complete":
        return
    rows = guest_rows(job["output"], (report, error))
    for name, value in rows.items():
        assert value["package_sha256"] == job["package_sha256"]
        save(directory, name, value)
    if error in rows:
        raise RuntimeError(rows[error]["error"][-900:])
    if rows.get(report, {}).get("phase") != "complete":
        resume(directory, report, receipts=lambda *_: rows)


def reconcile_operator():
    op = HERE / "kv8v5-operator"
    captures = json.loads((HERE / "attention-replay.json").read_bytes())["captures"]
    assert sha(op / "global.npz") == captures["global"]["disambiguation_qa-028"]["source_sha256"]
    assert sha(op / "window.npz") == captures["window"]["cpython-asyncio-8191"]["source_sha256"]
    assert sha(op / "table.npy") == "52c640426f47cf77d65c2121a86aebfd6156a43c5d36c0d9e7765d6786d309e4"
    op_assets = {name: op / name for name in ("run.py", "libkv.so", "window.npz", "global.npz", "table.npy")}
    op_assets["replay.py"] = HERE / "replay.py"
    reconcile_lane(op, op_assets, "operator-report", "operator-error")


def reconcile_serving():
    if (HERE / "armed.json").is_file() and native_ready():
        assets = {name: HERE / name for name in ("run.py", "focused_serving.py", "visit-retention.native",
                                                 "cache-build.json", "host-budget-launcher", "heldout_http.py",
                                                 "visit_serving.py", "armed.json")}
        assets["trajectories.json"] = HERE.parents[1] / "answer-path-quality/trajectories.json"
        reconcile_lane(HERE, assets, "kv-serving", "kv-error")


def main():
    errors = []
    for check in (reconcile_serving, reconcile_operator):
        try:
            check()
        except Exception as exc:
            errors.append(f"{check.__name__}: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
