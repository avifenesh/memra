"""Select file-backed complete experts for Memra's existing byte-identical overlay reader."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from study import PAGE, inputs, merge, read, save, sha


def difference(base, remove):
    out = []
    j = 0
    for lo, hi in base:
        while j < len(remove) and remove[j][1] <= lo:
            j += 1
        while j < len(remove) and remove[j][0] < hi:
            a, b = remove[j]
            if a > lo:
                out.append((lo, a))
            lo = max(lo, b)
            if b > hi:
                break
            j += 1
        if lo < hi:
            out.append((lo, hi))
    return out


def charge(ranges):
    pages = merge((a // PAGE * PAGE, (b + PAGE - 1) // PAGE * PAGE) for a, b in ranges)
    return sum(b-a for a, b in pages)


def stages(placement, files, runs, selected):
    removed = defaultdict(list)
    for layer, expert in selected:
        for f, lo, hi in runs[layer, expert]:
            removed[files[f]].append((int(lo), int(hi)))
    host_total = 0
    device_total = 0
    payload = 0
    for row in placement["shards"]:
        cut = merge(removed[row["file"]])
        base = row["host_ranges"]
        keep = difference(base, cut)
        size = sum(b-a for a, b in cut)
        assert sum(b-a for a, b in base) - sum(b-a for a, b in keep) == size
        meta = row["header_and_marker_ranges"]
        host_total += charge(meta + keep)
        # The byte-identical overlay opener checks all selected original tensors during boot.
        device_total += charge(meta + row["device_ranges"] + cut)
        payload += size
    return host_total, device_total, payload


def fit(c4, backing, geometry, output):
    files, runs, costs, placement, spec, prompts = inputs(c4, backing, geometry)
    other = [i for i in range(len(prompts)) if i not in spec["c4_slots"]]
    assert len(other) == 4
    counts = np.zeros(costs.shape)
    for i in other:
        for l in range(48):
            counts[l] += np.bincount(prompts[i][:, l].ravel(), minlength=384) / len(prompts[i])
    ordered = sorted(((int(l), int(e)) for l, e in zip(*np.nonzero(costs))),
                     key=lambda le: (counts[le], -int(costs[le]), le))
    limit = read(backing / "candidate/file-home-check.json")["full_model_expected_tmpfs_bytes"]["host"]
    full, startup, _ = stages(placement, files, runs, [])
    assert (full, startup) == tuple(placement["retained_tmpfs_pages"][p] for p in ("host", "device"))
    lo, hi = 0, len(ordered)
    while lo < hi:
        mid = (lo + hi) // 2
        if stages(placement, files, runs, ordered[:mid])[0] <= limit:
            hi = mid
        else:
            lo = mid + 1
    chosen = ordered[:lo]
    host, device, payload = stages(placement, files, runs, chosen)
    assert stages(placement, files, runs, chosen[:-1])[0] > limit >= max(host, device)
    assert sum(int(costs[l, e]) for l, e in chosen) == payload
    save(output, dict(checkpoint=placement["revision"], geometry_sha256=sha(geometry),
                      prompt_routes_sha256=spec["source_sha256"]["prompt-routes.txt"],
                      training_prompts=[spec["cases"][i] for i in other],
                      evaluation_prompts=[spec["cases"][i] for i in spec["c4_slots"]],
                      disk_backed_experts=sorted(chosen), overlay_expert_payload_bytes=payload,
                      ram_backed_host_pages_bytes=host, ram_backed_boot_pages_bytes=device,
                      original_candidate_host_pages_bytes=limit, original_base_host_pages_bytes=full,
                      scope="Complete host experts ordered by their frequency on four disjoint prompts. Native byte-identical overlay, all base shards on tmpfs. Boot includes original bytes for validating all selected experts. Page charges include aligned tensor, marker and header pages, and exclude file cache and non-shard process allocations."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("c4", "backing", "geometry", "output"):
        parser.add_argument(name, type=Path)
    fit(**vars(parser.parse_args()))
