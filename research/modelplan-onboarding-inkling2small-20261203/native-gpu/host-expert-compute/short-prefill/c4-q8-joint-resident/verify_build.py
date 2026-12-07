"""Collect the offline build of resident-first waves on the cumulative joint decoder."""

import fcntl
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-joint-shortlist"))
from collect_build import collect


if __name__ == "__main__":
    with (HERE / "build.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        collect(HERE, "bench-runs/memra-inkling2-small/kv-precision/c4-q8-joint-resident",
                "/home/avifenesh/projects/inference/memra-inkling2-joint-resident",
                "77cad59f7cc8f6d07eb4ccd37b1fa461d9ac584d", "5b2bf03e65f136cbbe2658dee595cf419ff0b8f0",
                ("grouped_resident_first_preserves_pageable_split_and_grouped_banked_fills",))
        if not (HERE / "cache-build.json").exists():
            unit = subprocess.check_output(["ssh", "linux", "systemctl", "--user", "show",
                                            "memra-inkling-joint-resident-build", "--property=ActiveState", "--value"],
                                           text=True, timeout=12).strip()
            if unit == "failed":
                raise RuntimeError("Joint resident-first offline build failed. Inspect the Linux build and test logs.")
