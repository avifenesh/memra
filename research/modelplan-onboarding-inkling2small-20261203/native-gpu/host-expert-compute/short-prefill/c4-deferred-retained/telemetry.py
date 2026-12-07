"""Attach process and device sampling to the four-user serving experiments."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT))
from launch import cli, guest_rows


def write(path, data):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def main():
    profiles = SHORT / "retained-transfer/divergence/native-visits/native-homes/backed-slots"
    sampler = (profiles / "sample_serving.py").read_text()
    phases = (profiles / "burst_phases.py").read_text()
    inventory = json.loads(cli("jobs", "ls", "rtx6000", "--json"))
    jobs = {row["jobId"]: row for row in (inventory if isinstance(inventory, list) else inventory["jobs"])}
    for directory, report in (
        (SHORT / "c4-q8-scaling", "c4-cold-experts"),
        (SHORT / "c4-q8-projections", "c4-cold-router"),
        (SHORT / "c4-q8-retention", "c4-retention"),
        (SHORT / "c4-q5-fold-projections", "kv-serving"),
        (SHORT / "c4-cold-router", "c4-cold-router"),
        (SHORT / "c4-cold-expert-backing", "c4-cold-experts"),
        (SHORT / "kv-c4-k8v5", "kv-serving"),
        (HERE, "c4-retained"),
    ):
        if not (directory / "job.json").exists():
            continue
        job = json.loads((directory / "job.json").read_bytes())
        receipt = directory / "phase-sampler-job.json"
        previous = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
        same = (previous.get("observed_job"), previous.get("package_sha256")) == (job["job"], job["package_sha256"])
        target = jobs.get(job["job"], {})
        last_sampler = jobs.get(previous.get("sampler_job"), {})
        failed = last_sampler.get("status") == "exited" and last_sampler.get("exitCode") != 0
        if same and failed:
            if target.get("status") != "running":
                write(receipt, dict(previous, sampler_exit_code=last_sampler["exitCode"],
                                    target_status=target.get("status"), sample_status="unavailable"))
                continue
            same = False
        if not same:
            if target.get("status") != "running" or job["package_sha256"] not in target["command"]:
                continue
            sampler_id = cli("exec", "--background", "rtx6000", "--", "python3", "-u", "-c", sampler,
                             job["job"], job["output"], job["package_sha256"], "--c4", report + ".json")
            assert re.fullmatch("[0-9a-f]{8,}", sampler_id)
            previous = dict(observed_job=job["job"], package_sha256=job["package_sha256"], sampler_job=sampler_id,
                            sampler_sha256=hashlib.sha256(sampler.encode()).hexdigest())
            write(receipt, previous)
        measured = directory / "serving-phases.json"
        if not (directory / (report + ".json")).is_file():
            continue
        if measured.is_file():
            last = json.loads(measured.read_bytes())
            if last["ended"] and last["sampler"] == previous["sampler_job"]:
                continue
        cli("exec", "--timeout", "25", "rtx6000", "--", "python3", "-c", phases, "--save-c4",
            job["output"], json.dumps(previous))
        row = guest_rows(job["output"], ("serving-phases",))["serving-phases"]
        assert row["package_sha256"] == job["package_sha256"] and row["sampler"] == previous["sampler_job"]
        write(measured, row)


if __name__ == "__main__":
    with (HERE / "telemetry.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
