"""Prove that backing each donated expert on disk preserves both original tmpfs waves."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "kv-c4-k8v5/extent-backing"))
from whole_experts import difference, charge
from study import merge


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def write(p, v):
    p.write_text(json.dumps(v, separators=(",", ":")) + "\n")


def make(out):
    out.mkdir(exist_ok=True)
    stock_path = SHORT / "c4-cold-expert-backing/staged-placement.json"
    g = SHORT / "kv-c4-k8v5/extent-backing"
    source = SHORT / "c4-q8-adaptive-residency/static"
    stock = read(stock_path)
    prior = read(source / "staged-placement.json")
    check = read(source / "stage-check.json")
    placement = read(source / "mean_4GiB-policy.json")
    assert (
        sha(stock_path) == check["source_placement_sha256"]
        and sha(source / "staged-placement.json") == check["candidate_placement_sha256"]
        and sha(source / "mean_4GiB-policy.json") == check["native_policy_sha256"]
    )
    old = read(g / "whole.json")
    ledger = read(SHORT / "c4-shard-backing/control/range-ledger.json")
    geom = g / "expert-ranges.npz"
    assert (
        sha(geom) == old["geometry_sha256"]
        and stock["revision"]
        == ledger["revision"]
        == check["checkpoint"]
        == old["checkpoint"]
    )
    moved = [
        (i, e)
        for i, (a, b) in enumerate(
            zip(
                stock["device_resident_ids"],
                placement["device_resident_ids"],
                strict=True,
            )
        )
        for e in sorted(set(a) - set(b))
    ]
    original = set(map(tuple, old["disk_backed_experts"]))
    assert len(original) == 443 and len(moved) == 339 and original.isdisjoint(moved)
    intervals = defaultdict(list)
    with np.load(geom, allow_pickle=False) as gz:
        files = gz["files"].tolist()
        runs = gz["runs"]
        for key in moved:
            for f, a, b in runs[key]:
                intervals[files[f]].append((int(a), int(b)))
    wire = 0
    coverage = {}
    total = 0
    stages = read(source / "extent-stages.json")
    rows = []
    changes = {}
    for regular, expanded in zip(stock["shards"], prior["shards"], strict=True):
        name = regular["file"]
        assert expanded["file"] == name
        wanted = merge(intervals[name])
        host = difference(expanded["host_ranges"], wanted)
        boot = merge(expanded["device_ranges"] + wanted)
        assert merge(host) == merge(regular["host_ranges"]) and boot == merge(
            regular["device_ranges"]
        )
        assert (
            charge(regular["header_and_marker_ranges"] + host)
            == regular["host_tmpfs_page_bytes"]
            and charge(regular["header_and_marker_ranges"] + boot)
            == regular["device_tmpfs_page_bytes"]
        )
        total += sum(b - a for a, b in wanted)
        obj = ledger["objects"][name]
        selected = []
        remaining = wanted
        # Ranges from either sealed ledger stream can serve raw bytes they cover.
        for side in ("device", "host"):
            for a, b, h in obj[side]["ranges"]:
                parts = [
                    (max(lo, a), min(hi, b))
                    for lo, hi in remaining
                    if a < hi and lo < b
                ]
                if parts:
                    selected.append(dict(lo=a, hi=b, sha256=h, parts=parts))
                    wire += b - a
                    remaining = difference(remaining, [(a, b)])
        assert not remaining, name
        if selected:
            coverage[name] = selected
        rows.append(
            dict(
                expanded,
                device_ranges=regular["device_ranges"],
                host_ranges=regular["host_ranges"],
                device_tmpfs_page_bytes=regular["device_tmpfs_page_bytes"],
                host_tmpfs_page_bytes=regular["host_tmpfs_page_bytes"],
            )
        )
        if wanted:
            changes[name] = dict(
                donor_payload_bytes=sum(b - a for a, b in wanted),
                donor_runs=len(wanted),
            )
    assert total == check["donor_bytes"] == 4286006784
    chosen = sorted(original.union(moved))
    selection = dict(
        old,
        disk_backed_experts=chosen,
        overlay_expert_payload_bytes=old["overlay_expert_payload_bytes"] + total,
        ram_backed_host_pages_bytes=stock["retained_tmpfs_pages"]["host"],
        ram_backed_boot_pages_bytes=stock["retained_tmpfs_pages"]["device"],
        scope="The 443 previously file-backed experts plus the 339 fixed experts converted to reusable GPU slots. Original control boot and serving shard extents are identical.",
    )
    write(out / "disk-selection.json", selection)
    candidate = dict(
        prior,
        shards=rows,
        retained_tmpfs_pages=stock["retained_tmpfs_pages"],
        whole_shard_bytes_read_by_wave=stock["whole_shard_bytes_read_by_wave"],
        estimated_host_headroom_bytes=stock["estimated_host_headroom_bytes"],
        historical_host_headroom_bytes=stock["historical_host_headroom_bytes"],
        device_wave_host_headroom_bytes=stock["device_wave_host_headroom_bytes"],
    )
    write(out / "disk-placement.json", candidate)
    staged = dict(
        stages,
        policy_sha256=sha(out / "disk-selection.json"),
        placement_sha256=sha(out / "disk-placement.json"),
        page_bytes=stock["retained_tmpfs_pages"],
        changed_shards=changes,
        normal_whole_publisher_fetch_wire_bytes=stock["whole_shard_bytes_read_by_wave"],
    )
    write(out / "disk-stages.json", staged)
    write(
        out / "donor-inputs.json",
        dict(
            ledger_sha256=sha(SHORT / "c4-shard-backing/control/range-ledger.json"),
            checkpoint=stock["revision"],
            objects=coverage,
        ),
    )
    proof = dict(
        check,
        candidate_stages_sha256=sha(out / "disk-stages.json"),
        candidate_placement_sha256=sha(out / "disk-placement.json"),
        selection_sha256=sha(out / "disk-selection.json"),
        donor_inputs_sha256=sha(out / "donor-inputs.json"),
        host_tmpfs_increment_bytes=0,
        device_wave_tmpfs_change_bytes=0,
        estimated_host_headroom_bytes=stock["estimated_host_headroom_bytes"],
        file_overlay_experts=len(chosen),
        previously_verified_experts=len(original),
        expected_overlay_payload_bytes=selection["overlay_expert_payload_bytes"],
        signed_source_bytes=wire,
        expected_native_checker_sha256=read(g / "full-verification.json")[
            "native_checker_sha256"
        ],
        scope="Every shard has identical boot and serving ranges and exact tmpfs page counts to the stock control. The additional file payload is reclaimable by the OS. Total resident working set and actual I/O still require measurement.",
    )
    write(out / "disk-check.json", proof)
    return proof


if __name__ == "__main__":
    p = make(HERE / "disk")
    print(
        {
            k: p[k]
            for k in (
                "file_overlay_experts",
                "host_tmpfs_increment_bytes",
                "signed_source_bytes",
                "expected_overlay_payload_bytes",
            )
        }
    )
