"""Collect the verified CPU build, submit one cumulative trial, and collect its results."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def read(path):
    return json.loads(path.read_bytes())


def fetch_build(collector):
    if (HERE/"cache-build.json").exists():
        return True
    remote = "bench-runs/memra-inkling2-small/kv-precision/c4-q8-combined/"
    status = subprocess.run(["ssh","-o","ConnectTimeout=5","linux","test","-s",remote+"SHA256SUMS"], timeout=12)
    if status.returncode == 1:
        return False
    status.check_returncode()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        files = ("SHA256SUMS","build.log","native.commit","native.patch","visit-retention.native","engine-tests.log","protocol-tests.log")
        subprocess.run(["rsync","-a",*[f"linux:{remote}{f}" for f in files], str(stage)+"/"], timeout=120, check=True)
        manifest = dict(line.split(maxsplit=1)[::-1] for line in (stage/"SHA256SUMS").read_text().splitlines())
        assert set(manifest) == {"visit-retention.native","native.patch","engine-tests.log","protocol-tests.log"}
        assert all(collector.sha(stage/k) == v for k,v in manifest.items())
        assert (HERE/"native.commit").read_bytes() == (stage/"native.commit").read_bytes()
        assert collector.sha(HERE/"native.patch") == manifest["native.patch"]
        parent = read(SHORT/"c4-q8-pinned-retained/cache-build.json")
        output = {}
        for name in ("engine","protocol"):
            lines = (stage/f"{name}-tests.log").read_text().splitlines()
            summary, = [line for line in lines if line.startswith("test result:")]
            assert "test result: ok." in summary and " 0 failed;" in summary and "ok. 0 passed;" not in summary
            output[name+"_tests"] = summary
        assert "decayed_votes_follow_the_cohort_and_count_duplicate_ranks_once ... ok" in (stage/"engine-tests.log").read_text()
        assert "joint_expert_transfers_require_an_explicit_schedule ... ok" in (stage/"protocol-tests.log").read_text()
        build = dict(native_commit=(stage/"native.commit").read_text().strip(), parent_commit=parent["native_commit"],
                     baseline_binary_sha256=parent["binary_sha256"], binary_sha256=manifest["visit-retention.native"],
                     source_patch_sha256=manifest["native.patch"], compiler_log_sha256=collector.sha(stage/"build.log"),
                     engine_test_log_sha256=manifest["engine-tests.log"], protocol_test_log_sha256=manifest["protocol-tests.log"],
                     cuda_arch="120a", build_host="Linux CPU, offline CUDA compilation", **output)
        for name in files:
            if name not in ("native.commit","native.patch"):
                (stage/name).replace(HERE/name)
        collector.save(HERE, "cache-build", build)
        return True


def main():
    collector = module("combined_collector", BASE/"reconcile.py")
    if not fetch_build(collector):
        return
    proof = read(HERE/"protocol-check.json")
    assert proof["driver_sha256"] == collector.sha(HERE/"focused_serving.py")
    assert proof["launcher_sha256"] == collector.sha(HERE/"run.py") and proof["test_sha256"] == collector.sha(HERE/"check_protocol.py")
    assert proof["late_four_user_steps"] == 360 and proof["changed_weak_head_rejected"] and proof["changed_answer_path_rejected"]
    pinned = SHORT/"c4-q8-pinned-retained/c4-transfer.json"
    decay = SHORT/"c4-q8-retention/c4-retention.json"
    eight = SHORT/"c4-q8-residual-projections/c4-cold-router.json"
    for report in (decay, eight):
        verified = read(report.with_name("http-verification.json"))
        assert verified["report_sha256"] == collector.sha(report)
    assert read(eight.with_name("http-verification.json"))["pinned_reference_sha256"] == collector.sha(pinned)
    assert read(pinned.with_name("http-verification.json"))["package_sha256"] == read(pinned)["package_sha256"]
    assert read(decay)["quality_preserved"] and read(eight)["quality"]["eight"]["measured_quality_preserved"]
    assert read(pinned)["measured_quality_preserved"] and collector.sha(HERE/"visit-retention.native") == read(HERE/"cache-build.json")["binary_sha256"]
    assets = {name: HERE/name for name in ("run.py","focused_serving.py","visit-retention.native","cache-build.json")}
    assets.update({"eight-projections.json":eight,"pinned-result.json":pinned,"decay-result.json":decay})
    collector.reconcile_lane(HERE, assets, "c4-combined", "c4-error")


if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
