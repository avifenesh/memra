"""Collect the audited native build and run the unchanged bracket on the sponsored card."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys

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
    run(lane=HERE, handoff_build=HERE)
    report = HERE / "c4-residency.json"
    if report.exists():
        for row in json.loads(report.read_bytes())["loads"]:
            marked = row["ready"]["exl3_settings"][
                "verified_expert_mapping_bytes_advised"
            ]
            assert marked == row["overlay"]["backing_file_bytes"] > 0


if __name__ == "__main__":
    with (HERE / "trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        main()
