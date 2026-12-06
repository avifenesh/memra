"""Price 2 MiB promotion from the authenticated 4 KiB sparse checkpoint allocation."""

import argparse
import hashlib
import json
from pathlib import Path

PAGE = 4096
PMD = 2 << 20


def merge(ranges):
    result = []
    for lo, hi in sorted(ranges):
        assert 0 <= lo < hi
        if result and lo <= result[-1][1]:
            result[-1][1] = max(hi, result[-1][1])
        else:
            result.append([lo, hi])
    return result


def coverage(ranges, alignment):
    return merge(
        [
            (lo // alignment * alignment, (hi + alignment - 1) // alignment * alignment)
            for lo, hi in ranges
        ]
    )


def interiors(allocated):
    result = []
    for lo, hi in allocated:
        start = (lo + PMD - 1) // PMD * PMD
        end = hi // PMD * PMD
        if start < end:
            result.append([start, end])
    return result


def size(runs):
    return sum(end - start for start, end in runs)


def price(path):
    src = json.loads(path.read_bytes())
    backed = set(src["required_file_backing"])
    rows = {}
    for shard in src["shards"]:
        if shard["file"] in backed:
            continue
        ranges = shard["host_ranges"] + shard["header_and_marker_ranges"]
        base = coverage(ranges, PAGE)
        assert size(base) == shard["host_tmpfs_page_bytes"]
        full = interiors(base)
        rows[shard["file"]] = {
            "base_page_bytes": size(base),
            "eligible_bytes": size(full),
            "eligible_runs": len(full),
            "naive_extra_bytes": size(coverage(ranges, PMD)) - size(base),
        }
    totals = {k: sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))}
    return {
        "checkpoint": src["revision"],
        "placement_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "file_backed": sorted(backed),
        "host_headroom_bytes": src["historical_host_headroom_bytes"],
        "totals": totals,
        "by_file": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("swaps", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {"incumbent": price(args.control), "swaps": price(args.swaps)}, indent=2
        )
    )
