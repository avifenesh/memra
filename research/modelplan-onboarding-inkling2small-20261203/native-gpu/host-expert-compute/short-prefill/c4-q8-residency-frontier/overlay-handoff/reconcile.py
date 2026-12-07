"""Collect the audited native build and run the unchanged bracket on the sponsored card."""

import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
FRONT = HERE.parent
SHORT = FRONT.parent
REMOTE = "bench-runs/memra-inkling2-small/kv-precision/c4-q8-overlay-handoff"
WORK = "/home/avifenesh/projects/inference/memra-inkling2-overlay-handoff"
PARENT = "5b2bf03e65f136cbbe2658dee595cf419ff0b8f0"
sys.path.insert(0, str(SHORT / "c4-q8-joint-shortlist"))
from collect_build import collect

sys.path.insert(0, str(FRONT / "joint-680"))
from serve import run


def collect_handoffs():
    report_path = HERE / "c4-residency.json"
    if not report_path.is_file():
        return
    report = json.loads(report_path.read_bytes())
    job = json.loads((HERE / "job.json").read_bytes())
    assert report["package_sha256"] == job["package_sha256"]
    cases = [(row["directory"], "ready.json", row) for row in report["loads"]]
    error_path = HERE / "c4-error.json"
    if (
        error_path.exists()
        and "physical host staging exceeds currently available RAM"
        in json.loads(error_path.read_bytes())["error"]
    ):
        cases.append((report["directory"], "host-deferred.json", None))
    for directory, filename, load in cases:
        assert Path(directory).name == directory and directory.startswith("model-")
        receipt = HERE / f"{directory}-{filename}"
        if receipt.exists():
            continue
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp) / filename
            subprocess.run(
                [
                    "instabox",
                    "pull",
                    "rtx6000",
                    f"{job['output']}/{directory}/{filename}",
                    str(path),
                ],
                check=True,
                timeout=60,
            )
            raw = path.read_bytes()
            data = json.loads(raw)
            if load is None:
                assert (
                    data["remaining_host_pages_bytes"]
                    > data["after_release"]["MemAvailable"]
                )
                summary = data
            else:
                assert data["ready"] == load["ready"]
                advised = load["ready"]["exl3_settings"][
                    "verified_expert_mapping_bytes_advised"
                ]
                assert advised == load["overlay"]["backing_file_bytes"] > 0
                summary = dict(
                    arm=load["arm"],
                    overlay_bytes_advised=advised,
                    before_handoff=data["before_handoff"],
                    after_release=data["after_release"],
                    after_verified_host_load=data["after_verified_host_load"],
                )
            pending = Path(tmp) / "receipt.json"
            summary.update(
                job=job["job"],
                package_sha256=job["package_sha256"],
                directory=directory,
                source_sha256=hashlib.sha256(raw).hexdigest(),
            )
            pending.write_text(json.dumps(summary, indent=2) + "\n")
            pending.replace(receipt)


def main():
    commit = (HERE / "native.commit").read_text().strip()
    collect(HERE, REMOTE, WORK, commit, PARENT)
    if not (HERE / "cache-build.json").is_file():
        return
    if not (HERE / "mapping-tests.log").exists():
        subprocess.run(
            ["rsync", "-rt", f"linux:{REMOTE}/mapping-tests.log", str(HERE)],
            check=True,
        )
    assert (
        "verified_mapping_refaults_original_inode_across_handoff ... ok"
        in (HERE / "mapping-tests.log").read_text()
    )
    try:
        run(lane=HERE, handoff_build=HERE)
    finally:
        collect_handoffs()


if __name__ == "__main__":
    with (HERE / "trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        main()
