"""Build the candidate's two publisher-authenticated sparse waves for the current 443-expert disk overlay."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from static import merge, pages
from price import digest, read


def encode(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def build(short, output):
    source = short / "kv-c4-k8v5/extent-backing"
    sys.path.insert(0, str(source))
    from whole_experts import difference

    study = read(output / "static.json")
    name = "mean_4GiB"
    trial = study["arms"][name]
    policy = output / (name + "-policy.json")
    rules = read(policy)
    baseline = read(source / "stages.json")
    disk = read(source / "whole.json")
    parent = gzip.decompress(
        (short / "c4-cold-expert-backing/staged-placement.json.gz").read_bytes()
    )
    assert (
        sha256(parent).hexdigest() == baseline["placement_sha256"]
        and digest(policy) == trial["native_policy_sha256"]
    )
    base = json.loads(parent)
    assert base["revision"] == study["checkpoint"] == baseline["checkpoint"]
    selected = [
        (l, e)
        for l, ids in enumerate(base["device_resident_ids"])
        for e in sorted(set(ids) - set(rules["device_resident_ids"][l]))
    ]
    assert len(selected) == trial["extra_slots"] and not set(selected).intersection(
        map(tuple, disk["disk_backed_experts"])
    )
    assert all(
        set(b).issubset(a)
        for a, b in zip(
            base["device_resident_ids"], rules["device_resident_ids"], strict=True
        )
    )
    geom = source / "expert-ranges.npz"
    assert (
        digest(geom) == disk["geometry_sha256"]
        and digest(source / "whole.json") == baseline["policy_sha256"]
    )
    by_file = defaultdict(list)
    with np.load(geom, allow_pickle=False) as f:
        files, runs = f["files"].tolist(), f["runs"]
        for layer, expert in selected:
            for idx, lo, hi in runs[layer, expert]:
                by_file[files[int(idx)]].append((int(lo), int(hi)))
    bytecount = lambda runs: sum(hi - lo for lo, hi in runs)
    moved = sum(bytecount(row) for row in by_file.values())
    assert moved == trial["donor_weight_bytes"]
    sums = dict(device=0, host=0)
    shards = []
    for row in base["shards"]:
        m = merge(by_file[row["file"]])
        dev = merge(difference(row["device_ranges"], m))
        host = merge(row["host_ranges"] + m)
        assert bytecount(dev) + bytecount(m) == bytecount(
            row["device_ranges"]
        ) and bytecount(host) - bytecount(m) == bytecount(row["host_ranges"])
        assert merge(dev + host) == merge(row["device_ranges"] + row["host_ranges"])
        item = dict(row, device_ranges=dev, host_ranges=host)
        for wave in sums:
            key = wave + "_tmpfs_page_bytes"
            assert row[key] == pages(
                row["header_and_marker_ranges"] + row[wave + "_ranges"]
            )
            item[key] = pages(item["header_and_marker_ranges"] + item[wave + "_ranges"])
            sums[wave] += item[key]
        shards.append(item)
    old = base["retained_tmpfs_pages"]
    delta = sums["host"] - old["host"]
    devdelta = sums["device"] - old["device"]
    candidate = dict(
        base,
        device_resident_ids=rules["device_resident_ids"],
        shards=shards,
        retained_tmpfs_pages=sums,
        host_payload=base["host_payload"] + moved,
        resident_payload=base["resident_payload"] - moved,
        base_decode_slot_bytes=base["base_decode_slot_bytes"] + moved,
        base_decode_slot_counts=rules["decode_cache_slots"],
        estimated_host_headroom_bytes=base["estimated_host_headroom_bytes"] - delta,
        historical_host_headroom_bytes=base["historical_host_headroom_bytes"] - delta,
        device_wave_host_headroom_bytes=base["device_wave_host_headroom_bytes"]
        - devdelta,
        whole_shard_bytes_read_by_wave={
            wave: sum(row["bytes"] for row in shards if row[wave + "_ranges"])
            for wave in sums
        },
    )
    assert (
        candidate["required_file_backing"] == []
        and candidate["estimated_host_headroom_bytes"] > 0
    )
    assert (
        candidate["resident_payload"] + candidate["base_decode_slot_bytes"]
        == base["resident_payload"] + base["base_decode_slot_bytes"]
    )
    physical = output / "staged-placement.json"
    encode(physical, candidate)
    changed = {
        key: dict(
            values,
            boot_pages_bytes=next(
                row["device_tmpfs_page_bytes"] for row in shards if row["file"] == key
            ),
            host_pages_bytes=next(
                row["host_tmpfs_page_bytes"] for row in shards if row["file"] == key
            ),
        )
        for key, values in baseline["changed_shards"].items()
    }
    stages = dict(
        baseline,
        parent_sha256=baseline["placement_sha256"],
        placement_sha256=digest(physical),
        page_bytes=sums,
        changed_shards=changed,
        normal_whole_publisher_fetch_wire_bytes=candidate[
            "whole_shard_bytes_read_by_wave"
        ],
        expert_payload=candidate["resident_payload"],
        gpu_resident_experts=trial["fixed_ids"],
    )
    encode(output / "extent-stages.json", stages)
    info = dict(
        checkpoint=study["checkpoint"],
        study_sha256=digest(output / "static.json"),
        native_policy_sha256=digest(policy),
        candidate_placement_sha256=digest(physical),
        candidate_stages_sha256=digest(output / "extent-stages.json"),
        source_placement_sha256=baseline["placement_sha256"],
        source_overlay_sha256=baseline["policy_sha256"],
        extra_slots=len(selected),
        donor_bytes=moved,
        changed_weight_shards=sum(bool(v) for v in by_file.values()),
        host_tmpfs_increment_bytes=delta,
        device_wave_tmpfs_change_bytes=devdelta,
        estimated_host_headroom_bytes=candidate["estimated_host_headroom_bytes"],
        matched_base_gpu_charge_bytes=base["resident_payload"]
        + base["base_decode_slot_bytes"]
        + base["shared_top8_upload_bytes"],
        file_overlay_experts=len(disk["disk_backed_experts"]),
        scope="Compared to the actual Q8 serving wave plan with the existing 443-expert disk overlay. Sparse host pages and native allocation sizes are exact. Host headroom uses the historical available memory estimate. Peak CUDA allocator and OS pressure are measured at load time.",
    )
    encode(output / "stage-check.json", info)
    (output / "staged-placement.json.gz").write_bytes(
        gzip.compress(physical.read_bytes(), mtime=0)
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
