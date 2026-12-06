"""Derive the two sparse writer plans for an authenticated complete-expert overlay."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from study import merge, read, save, sha
from whole_experts import charge, difference


def prepare(geometry, policy_file, parent, output, receipt):
    policy = read(policy_file)
    base = read(parent)
    assert base["revision"] == policy["checkpoint"] and sha(geometry) == policy["geometry_sha256"]
    with np.load(geometry, allow_pickle=False) as data:
        files, runs = data["files"].tolist(), data["runs"]
    cold = defaultdict(list)
    for layer, expert in policy["disk_backed_experts"]:
        assert expert not in base["device_resident_ids"][layer]
        for f, lo, hi in runs[layer, expert]:
            cold[files[f]].append([int(lo), int(hi)])
    changed = []
    sums = {"host": 0, "device": 0}
    details = {}
    for row in base["shards"]:
        selected = merge(cold[row["file"]])
        removed_bytes = sum(hi-lo for lo,hi in selected)
        original = row["host_ranges"]
        hot = difference(original, selected)
        boot = merge(row["device_ranges"] + selected)
        assert sum(b-a for a,b in original)-sum(b-a for a,b in hot) == removed_bytes
        assert sum(b-a for a,b in boot)-sum(b-a for a,b in row["device_ranges"]) == removed_bytes
        assert merge(boot+hot) == merge(row["device_ranges"]+original)
        meta = row["header_and_marker_ranges"]
        copy = dict(row, host_ranges=hot, device_ranges=boot)
        for side in sums:
            n = charge(meta + copy[side + "_ranges"])
            copy[side + "_tmpfs_page_bytes"] = n
            sums[side] += n
        changed.append(copy)
        if selected:
            details[row["file"]] = dict(overlay_payload_bytes=removed_bytes,
                                        boot_pages_bytes=copy["device_tmpfs_page_bytes"],
                                        host_pages_bytes=copy["host_tmpfs_page_bytes"])
    assert sums == {"host": policy["ram_backed_host_pages_bytes"], "device": policy["ram_backed_boot_pages_bytes"]}
    assert sum(v["overlay_payload_bytes"] for v in details.values()) == policy["overlay_expert_payload_bytes"]
    physical = dict(base, shards=changed, required_file_backing=[], retained_tmpfs_pages=sums,
                    whole_shard_bytes_read_by_wave={k: sum(r["bytes"] for r in changed if r[k+"_ranges"]) for k in sums},
                    scope="All original shard inodes in tmpfs. Boot includes original expert bytes for the native byte-identical overlay opener. Host serving keeps those bytes in the separate disk overlay.")
    save(output, physical)
    save(receipt, dict(checkpoint=base["revision"], parent_sha256=sha(parent), policy_sha256=sha(policy_file),
                       placement_sha256=sha(output), page_bytes=sums, changed_shards=details,
                       normal_whole_publisher_fetch_wire_bytes=physical["whole_shard_bytes_read_by_wave"],
                       expert_payload=base["resident_payload"], gpu_resident_experts=sum(map(len,base["device_resident_ids"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("geometry", "policy_file", "parent", "output", "receipt"):
        parser.add_argument(k, type=Path)
    prepare(**vars(parser.parse_args()))
