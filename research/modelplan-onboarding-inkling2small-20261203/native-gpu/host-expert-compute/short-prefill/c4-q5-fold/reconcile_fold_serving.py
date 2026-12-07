"""Stage the tested native Q5 fold and collect its sponsored four-user measurements."""

import fcntl
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kv-c4-k8v5"
FOLD = BASE / "kv8v5-fold-candidate"
REMOTE = "bench-runs/memra-inkling2-small/kv-precision/kv-c4-k8v5/kv8v5-fold-candidate/native-build/"


def collect_build(collector, parent):
    proof = HERE / "cache-build.json"
    binary = HERE / "visit-retention.native"
    if proof.is_file():
        assert collector.sha(binary) == json.loads(proof.read_bytes())["binary_sha256"]
        return True
    remote = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "linux"]
    available = subprocess.run([*remote, "test", "-s", REMOTE + "SHA256SUMS"], timeout=10)
    if available.returncode == 1:
        return False
    available.check_returncode()
    expected = json.loads((FOLD / "build.json").read_bytes())
    assert expected["native_parent"] == parent["build"]["native_commit"]
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        names = ("inkling2-exl3", "tests.log", "build.log", "source.patch", "SHA256SUMS")
        subprocess.run(
            ["rsync", "-a", *(f"linux:{REMOTE}{name}" for name in names), str(stage)], check=True, timeout=65
        )
        sums = {
            Path(name).name: sha
            for sha, name in (line.split() for line in (stage / "SHA256SUMS").read_text().splitlines())
        }
        assert set(sums) == {"inkling2-exl3", "tests.log", "build.log"}
        for name, sha in sums.items():
            assert collector.sha(stage / name) == sha
        assert (
            collector.sha(stage / "source.patch")
            == expected["patch_sha256"]
            == collector.sha(FOLD / "q5-fold.patch")
        )
        log = (stage / "tests.log").read_text()
        tests = re.search(r"test result: ok\. ([1-9]\d*) passed; 0 failed;[^\n]+", log)
        assert tests and "asymmetric" in log and sums["inkling2-exl3"] != parent["build"]["binary_sha256"]
        (stage / "inkling2-exl3").replace(binary)
        (stage / "tests.log").replace(HERE / "engine-tests.log")
        collector.save(
            HERE,
            "cache-build",
            dict(
                native_commit=expected["native_parent"],
                patch_sha256=expected["patch_sha256"],
                binary_sha256=sums["inkling2-exl3"],
                test_log_sha256=sums["tests.log"],
                build_log_sha256=sums["build.log"],
                engine_tests=tests.group(),
                parent_package_sha256=parent["package_sha256"],
                control_package_sha256=parent["build"]["control_package_sha256"],
            ),
        )
    return True


def main(projections=None):
    spec = importlib.util.spec_from_file_location("kv_collector", BASE / "reconcile.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    parent = json.loads((BASE / "kv-serving.json").read_bytes())
    operator = json.loads((FOLD / "operator-report.json").read_bytes())
    assert parent["phase"] == operator["phase"] == "complete"
    assert operator["package_sha256"] == collector.sha(FOLD / "files.json")
    assert all(operator["cases"][name]["median_paired_speedup"]["K8/V5"] > 1 for name in ("global", "window"))
    if not collect_build(collector, parent):
        return
    reference = dict(
        package_sha256=parent["package_sha256"],
        receipt_sha256=collector.sha(BASE / "kv-serving.json"),
        q8_golden_sha256=parent["arms"]["q8"]["golden_sha256"],
        operator_sha256=collector.sha(FOLD / "operator-report.json"),
    )
    collector.save(HERE, "fold-reference", reference)
    assets = {
        name: BASE / name
        for name in (
            "run.py",
            "focused_serving.py",
            "host-budget-launcher",
            "heldout_http.py",
            "visit_serving.py",
            "armed.json",
            "grant_profiles.py",
        )
    }
    for name in ("visit-retention.native", "cache-build.json", "fold-reference.json", "fold_comparison.py"):
        assets[name] = HERE / name
    assets["trajectories.json"] = BASE.parents[1] / "answer-path-quality/trajectories.json"
    if projections:
        for name in ("projection-plan.json", "projection_trial.py"):
            assets[name] = projections / name
    collector.reconcile_lane(projections or HERE, assets, "kv-serving", "kv-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
