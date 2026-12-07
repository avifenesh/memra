"""Run the 680-slot placement through the existing three-load native/Layby crossover."""

import fcntl
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
LANE = HERE / "solo-680"
SOURCE = HERE.parent / "c1-q8-adaptive-residency"


def load_package():
    sys.path.insert(0, str(SOURCE))
    spec = importlib.util.spec_from_file_location(
        "authenticated_solo_placements", SOURCE / "reconcile.py"
    )
    placement = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(placement)
    return placement


def main():
    if not (HERE / "disk/disk-qualified.json").exists():
        return
    LANE.mkdir(exist_ok=True)
    with (LANE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        p = load_package()
        collector = p.module("generic_solo_result_collector", p.BASE / "reconcile.py")
        cert = p.read(HERE / "disk/disk-qualified.json")
        proof = p.read(HERE / "disk/disk-check.json")
        assert (
            cert["policy_sha256"] == proof["selection_sha256"]
            and cert["native_bound_experts"] == 1123
        )
        assert (
            cert["checked_weights_bytes"] == proof["expected_overlay_payload_bytes"]
            and cert["new_donors"] == 680
        )
        assets = {name: SOURCE / name for name in p.ASSETS[:3]}
        assets.update({name: LANE / name for name in p.ASSETS[3:]})
        assets.update({name: HERE / "disk" / name for name in p.DISK_ASSETS})
        assets["candidate-policy.json"] = HERE / "disk/expert-policy.json"
        preflight = LANE / "preflight.json"
        if not preflight.exists():
            p.select(LANE, HERE)
            with tempfile.TemporaryDirectory(dir=LANE) as tmp:
                staged = Path(tmp)
                for name, path in assets.items():
                    shutil.copyfile(path, staged / name)
                hashes = {k: p.sha(staged / k) for k in assets}
                p.save(staged / "files.json", hashes)
                package = p.sha(staged / "files.json")
                guest = p.ENGINE + "/memra-mel-" + LANE.name + "-" + package[:16]
                subprocess.run(
                    ["instabox", "push", "rtx6000", str(staged) + "/", guest],
                    check=True,
                    timeout=85,
                )
                composed = p.check_guest(guest, package)
                stock, candidate = composed["layouts"]
                assert (
                    candidate["fixed_experts"] == 5934
                    and candidate["tiers"][-1] == 1106
                )
                assert (
                    candidate["policy_sha256"] == proof["native_policy_sha256"]
                    and stock["sparse_wave_bytes"] == candidate["sparse_wave_bytes"]
                )
                p.save(preflight, composed)
        composed = p.read(preflight)
        if not (LANE / "job.json").exists():
            hashes = {k: p.sha(v) for k, v in assets.items()}
            package = sha256((json.dumps(hashes, indent=2) + "\n").encode()).hexdigest()
            assert package == composed["package_sha256"]
        collector.reconcile_lane(LANE, assets, "placement-result", "c4-error")
        job = p.read(LANE / "job.json")
        assert job["package_sha256"] == composed["package_sha256"]
        p.collect_originals(LANE, job)


if __name__ == "__main__":
    main()
