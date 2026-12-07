"""Submit and collect the fixed-checkpoint, four-user expert placement crossover."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from verify import verify

HERE = Path(__file__).resolve().parent
FRONT = HERE.parent
SHORT = FRONT.parent
SOURCE = SHORT / "c4-q8-adaptive-residency"
PARENT = SHORT / "c4-q8-joint-shortlist"
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module

sys.path.insert(0, str(SHORT / "c4-q8-joint-resident"))
from select_control import select_control

ARCHIVE = "placement-client-records.tar.gz"
RECORDS = """
import json, os, pathlib, sys, tarfile, tempfile
out=pathlib.Path(sys.argv[1])
name='c4-residency.json'
report=json.loads((out/name).read_bytes())
assert report['package_sha256']==sys.argv[2] and report['phase']=='complete'
with tempfile.NamedTemporaryFile(dir=out,delete=False) as tmp:
    with tarfile.open(fileobj=tmp,mode='w:gz') as archive:
        archive.add(out/name,arcname='report.json')
        for load in report['loads']:
            folder=pathlib.Path(load['directory'])
            assert str(folder)==folder.name and folder.name.startswith('model-')
            for i in (1,2):
                for name in ('http-result.json','http-workload.json','turns.jsonl'):
                    path=folder/f'http-{i}'/name
                    archive.add(out/path,arcname=str(path))
os.replace(tmp.name,out/sys.argv[3])
"""


def read(path):
    return json.loads(path.read_bytes())


def collect(collector, reported, job, proof, lane):
    if (lane / "original-client-check.json").exists() or reported.get(
        "phase"
    ) != "complete":
        return
    with tempfile.TemporaryDirectory(dir=lane) as temp:
        work = Path(temp)
        raw = work / ARCHIVE
        subprocess.run(
            [
                "instabox",
                "exec",
                "--timeout",
                "45",
                "rtx6000",
                "--",
                "/opt/venv/bin/python",
                "-c",
                RECORDS,
                job["output"],
                job["package_sha256"],
                ARCHIVE,
            ],
            check=True,
            timeout=65,
        )
        subprocess.run(
            ["instabox", "pull", "rtx6000", job["output"] + "/" + ARCHIVE, str(raw)],
            check=True,
            timeout=75,
        )
        with tarfile.open(raw) as bundle:
            assert len(bundle.getmembers()) == len(
                set(bundle.getnames())
            ) == 19 and all(m.isfile() for m in bundle)
            bundle.extractall(work, filter="data")
        report = read(work / "report.json")
        assert report == reported
        stock = read(SHORT / "kv-c4-k8v5/kv-serving.json")["arms"]["q8"]
        outcome = verify(work, report, stock, proof, job["package_sha256"])
        outcome.update(
            archive_sha256=collector.sha(raw),
            report_sha256=collector.sha(lane / "c4-residency.json"),
        )
        raw.replace(lane / ARCHIVE)
        collector.save(lane, "original-client-check", outcome)


def run(
    preflight_only=False,
    *,
    lane=HERE,
    disk=FRONT / "disk",
    policy=FRONT / "disk/expert-policy.json",
    donors=680,
    handoff_build=None,
):
    collector = module("joint_residency_collector", BASE / "reconcile.py")
    proof = read(disk / "disk-check.json")
    cert = read(disk / "disk-qualified.json")
    assert (
        cert["native_checker_sha256"] == proof["expected_native_checker_sha256"]
        and cert["policy_sha256"] == proof["selection_sha256"]
    )
    assert (
        cert["native_bound_experts"] == proof["file_overlay_experts"] == 443 + donors
        and cert["new_donors"] == proof["extra_slots"] == donors
        and collector.sha(policy) == proof["native_policy_sha256"]
        and proof["host_tmpfs_increment_bytes"] == 0
    )
    verified = read(PARENT / "http-verification.json")
    baseline = PARENT / "c4-joint-shortlist.json"
    assert verified["report_sha256"] == collector.sha(baseline) and verified[
        "archive_sha256"
    ] == collector.sha(PARENT / "verified-client-records.tar.gz")
    selected = select_control(verified)
    assert selected["arm"] == "joint_shortlist_decay"
    setting = lane / "placement-control.json"
    if not setting.exists():
        collector.save(lane, "placement-control", selected)
    assert read(setting) == selected
    assets = {
        "run.py": SOURCE / "run.py",
        "focused_serving.py": SOURCE / "focused_serving.py",
        "placement-control.json": setting,
        "pinned-result.json": SHORT / "c4-q8-pinned-retained/c4-transfer.json",
        "joint-verified.json": PARENT / "http-verification.json",
        "joint-parent.json": baseline,
        "select_control.py": SHORT / "c4-q8-joint-resident/select_control.py",
        "candidate-stage-check.json": disk / "disk-check.json",
        "candidate-policy.json": policy,
        "candidate-placement.json": disk / "disk-placement.json",
        "candidate-stages.json": disk / "disk-stages.json",
        "candidate-selection.json": disk / "disk-selection.json",
        "candidate-overlay.json": disk / "disk-qualified.json",
        "late_cpu.py": SHORT / "c4-q8-gather-vector/late_cpu.py",
    }
    if handoff_build is not None:
        assets["placement_serving.py"] = assets["focused_serving.py"]
        assets["focused_serving.py"] = handoff_build / "focused_serving.py"
        for name in ("visit-retention.native", "cache-build.json", "native.patch"):
            assets[name] = handoff_build / name
    observer = read(SHORT / "c4-q8-gather-vector/worker-observer.json")
    assert collector.sha(assets["late_cpu.py"]) == observer["observer_sha256"]
    assert observer["cases"]["created_after_load"]["gather_worker_count"] == 4
    preflight = lane / (
        "pending-preflight.json" if preflight_only else "preflight.json"
    )
    if preflight_only or not (lane / "job.json").exists():
        hashes = {k: collector.sha(v) for k, v in assets.items()}
        package = sha256((json.dumps(hashes, indent=2) + "\n").encode()).hexdigest()
        if not preflight.exists() or read(preflight)["package_sha256"] != package:
            with tempfile.TemporaryDirectory(dir=lane) as temp:
                staged = Path(temp)
                for k, v in assets.items():
                    shutil.copyfile(v, staged / k)
                collector.save(staged, "files", hashes)
                assert collector.sha(staged / "files.json") == package
                guest = (
                    "/data/workspace/inkling-small/engine/memra-mel-"
                    + lane.name
                    + "-"
                    + package[:16]
                )
                subprocess.run(
                    ["instabox", "push", "rtx6000", str(staged) + "/", guest],
                    check=True,
                    timeout=85,
                )
                cmd = [
                    "instabox",
                    "exec",
                    "--timeout",
                    "75",
                    "rtx6000",
                    "--",
                    "/opt/venv/bin/python",
                    "-c",
                    (HERE / "check_guest.py").read_text(),
                    guest,
                    package,
                ]
                receipt = json.loads(
                    subprocess.check_output(cmd, text=True, timeout=95)
                )
                assert (
                    receipt["package_sha256"] == package
                    and len(receipt["baseline_rates"]) == 2
                    and receipt["request_shapes"] == 4
                )
                collector.save(lane, preflight.stem, receipt)
    if preflight_only:
        return
    collector.reconcile_lane(lane, assets, "c4-residency", "c4-error")
    job = read(lane / "job.json")
    assert job["package_sha256"] == read(preflight)["package_sha256"]
    path = lane / "c4-residency.json"
    if path.exists():
        collect(collector, read(path), job, proof, lane)


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        if sys.argv[1:] not in ([], ["preflight"]):
            raise SystemExit("expected optional preflight")
        run(preflight_only=bool(sys.argv[1:]))
