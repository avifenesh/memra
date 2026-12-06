"""Collect the CPU loader qualification for the frozen complete-expert backing map."""

import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = "bench-runs/memra-inkling2-small/kv-precision/extent-backing/full-verification.json"


def validate(row):
    policy = json.loads((HERE / "whole.json").read_bytes())
    sample = json.loads((HERE / "sample-verification.json").read_bytes())
    assert row["checkpoint"] == policy["checkpoint"]
    assert row["policy_sha256"] == hashlib.sha256((HERE / "whole.json").read_bytes()).hexdigest()
    assert row["native_checker_sha256"] == sample["native_checker_sha256"]
    assert row["native_bound_experts"] == len(policy["disk_backed_experts"]) == row["count"]
    assert row["planes"] == row["count"] * 12 and row["all_twelve_planes_disk_backed"]
    assert row["checked_weights_bytes"] == row["payload_bytes"] == policy["overlay_expert_payload_bytes"]
    assert row["contiguous_weight_span_per_expert"] and sample["recomputed_receipt_corruption_rejected"]
    assert sum(v["selected_bytes"] for v in row["files"].values()) == row["payload_bytes"]
    assert len(row["shard_sha256"]) == 64


def main():
    output = HERE / "full-verification.json"
    if output.exists():
        validate(json.loads(output.read_bytes()))
        return
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "linux",
                             f"if test -s {REMOTE}; then cat {REMOTE}; else systemctl --user is-active memra-inkling-c4-host-expert-overlay.service >&2; fi"],
                            capture_output=True, text=True, timeout=15)
    if not result.stdout.strip() and result.returncode == 0 and result.stderr.strip() == "active":
        return
    result.check_returncode()
    row = json.loads(result.stdout)
    validate(row)
    tmp = output.with_suffix(".pending")
    tmp.write_text(json.dumps(row, indent=2) + "\n")
    tmp.replace(output)


if __name__ == "__main__":
    main()
