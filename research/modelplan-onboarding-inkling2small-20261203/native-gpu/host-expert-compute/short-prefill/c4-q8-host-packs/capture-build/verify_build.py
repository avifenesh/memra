"""Collect the offline build of retained host pack caching on the cumulative decoder."""

import fcntl
from hashlib import file_digest
import json
import os
import tempfile
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "c4-q8-joint-shortlist"))
from collect_build import collect


if __name__ == "__main__":
    with (HERE / "build.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        collect(HERE, "bench-runs/memra-inkling2-small/kv-precision/c4-q8-host-packs/capture-build",
                "/home/avifenesh/projects/inference/memra-inkling2-host-pack-routes",
                "c12773eadced0b6f939e7f569f2a5190b70f3990", "eb73cbd399d0bea719e0cea2b590274463eb34ea",
                ("retained_pack_slots_reproduce_eligible_checkpoint_geometry", "retained_pack_lru_protects_same_group_sources"))
        if not (HERE / "cache-build.json").exists():
            unit = subprocess.check_output(["ssh", "linux", "systemctl", "--user", "show",
                                            "memra-inkling-host-pack-routes-build", "--property=ActiveState", "--value"],
                                           text=True, timeout=12).strip()
            if unit == "failed":
                raise RuntimeError("Host packs offline build failed. Inspect the Linux build and test logs.")
