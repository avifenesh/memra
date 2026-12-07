"""Collect the signed weight proof and reprice each actual serving capture when it arrives."""

import fcntl
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
REMOTE = "bench-runs/memra-inkling2-small/kv-precision/c4-q8-residency-frontier/disk/disk-qualified.json"


def read(p):
    return json.loads(p.read_bytes())


def qualified(path):
    receipt = read(path)
    check = read(HERE / "disk/disk-check.json")
    assert receipt["checkpoint"] == check["checkpoint"]
    for measured, field in (
        ("policy_sha256", "selection_sha256"),
        ("source_sha256", "donor_inputs_sha256"),
        ("native_checker_sha256", "expected_native_checker_sha256"),
        ("native_bound_experts", "file_overlay_experts"),
        ("checked_weights_bytes", "expected_overlay_payload_bytes"),
        ("new_donors", "extra_slots"),
        ("donor_bytes", "donor_bytes"),
        ("signed_bytes", "signed_source_bytes"),
        (
            "control_experts_validated_against_original_receipt",
            "previously_verified_experts",
        ),
    ):
        assert receipt[measured] == check[field]
    donors = read(HERE / "prefill-first.json")["cold_donor_ranking"][
        : check["extra_slots"]
    ]
    assert (
        receipt["all_twelve_planes_disk_backed"]
        and receipt["rejected_resealed_donor_corruption"] in donors
    )
    assert (
        sum(r["payload_bytes"] for r in receipt["shards"].values())
        == check["donor_bytes"]
    )
    assert (
        sum(r["wire_bytes"] for r in receipt["shards"].values())
        == check["signed_source_bytes"]
    )


def main():
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        dest = HERE / "disk/disk-qualified.json"
        if not dest.exists():
            ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "linux"]
            state = subprocess.run([*ssh, "test", "-s", REMOTE], timeout=10)
            if state.returncode == 0:
                with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                    source = Path(tmp) / dest.name
                    subprocess.run(
                        ["rsync", "-a", "linux:" + REMOTE, str(source)],
                        check=True,
                        timeout=20,
                    )
                    qualified(source)
                    source.replace(dest)
            elif state.returncode != 1:
                print(
                    "Weight certificate collection unavailable",
                    state.returncode,
                    file=sys.stderr,
                )
        for mode, sources in (
            ("solo", [SHORT / "c1-q8-route-capture/route-bounds.json"]),
            ("joint", [SHORT / "c4-q8-host-packs/route-physical-limits.json"]),
        ):
            output = HERE / ("actual-" + mode + ".json")
            if not all(p.exists() for p in sources):
                continue
            inputs = [*sources, HERE / "price_live.py"]
            if mode == "joint":
                inputs.extend([HERE / "bank_counts.py", HERE / "resident_windows.py",
                               SHORT / "c4-q8-joint-resident/cuda-verification.json"])
            evidence = {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}
            if output.exists() and read(output).get("analysis_inputs_sha256") == evidence:
                continue
            python = sys.executable
            if importlib.util.find_spec("numpy") is None:
                python = str(Path.home() / ".local/share/uv/tools/mlx-lm/bin/python")
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                pending = Path(tmp) / output.name
                subprocess.run(
                    [python, str(HERE / "price_live.py"), mode, str(pending)],
                    check=True,
                    timeout=35,
                )
                saved = read(pending)
                assert (
                    saved["policy_sha256"]
                    == sha256(
                        (HERE / "disk/expert-policy.json").read_bytes()
                    ).hexdigest()
                )
                saved["analysis_inputs_sha256"] = evidence
                pending.write_text(json.dumps(saved, indent=2) + "\n")
                pending.replace(output)
        if (HERE / "actual-joint.json").is_file():
            python = sys.executable if importlib.util.find_spec("numpy") else str(
                Path.home() / ".local/share/uv/tools/mlx-lm/bin/python"
            )
            subprocess.run([python, str(HERE / "pooled-slots/live_windows.py")], check=True, timeout=45)


if __name__ == "__main__":
    main()
