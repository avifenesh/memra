"""Collect the offline build of single-row BF16 projections on the cumulative decoder."""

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
        collect(HERE, "bench-runs/memra-inkling2-small/kv-precision/c1-q8-solo-projections",
                "/home/avifenesh/projects/inference/memra-inkling2-solo-projections",
                "4914c93b15ba016d7d9bc5bd39081ef5a33348db", "77cad59f7cc8f6d07eb4ccd37b1fa461d9ac584d",
                ("solo_bf16_dispatch_requires_measured_geometry",))
        if not (HERE / "cache-build.json").exists():
            unit = subprocess.check_output(["ssh", "linux", "systemctl", "--user", "show",
                                            "memra-inkling-solo-projections-build", "--property=ActiveState", "--value"],
                                           text=True, timeout=12).strip()
            if unit == "failed":
                raise RuntimeError("Solo BF16 offline build failed. Inspect the Linux build and test logs.")
