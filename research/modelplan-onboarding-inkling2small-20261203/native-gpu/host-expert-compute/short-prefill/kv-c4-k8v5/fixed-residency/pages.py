"""Reprice both sparse preload waves from authenticated source offsets after the fixed swaps."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

from study import read, save, sha


def charge(short, bench, backing, policy, output):
    sys.path[:0] = [
        str(short / name)
        for name in ("sharding/wave-cache", "retained-transfer/elastic")
    ]
    from file_home import page_bytes
    from io_probe import index
    from make_variants import merged, missing

    frozen = read(policy)
    header = short / "decode-transfer/live-header-layout.json"
    assert sha(header) == frozen["source_headers_sha256"]
    pairs = {
        (layer, expert)
        for layer, incoming, outgoing in frozen["moves"]
        for expert in (incoming, outgoing)
    }
    spans = index(bench / "combined-memory-backup/mel-full-source", read(header), pairs)
    swapped = {"device": defaultdict(list), "host": defaultdict(list)}
    for layer, incoming, outgoing in frozen["moves"]:
        for side, expert in (("host", incoming), ("device", outgoing)):
            for file, lo, hi in spans[layer, expert]:
                swapped[side][file].append([lo, hi])
    result = {}
    for arm in ("control", "candidate"):
        placement_path = backing / arm / "placement.json"
        placement = read(placement_path)
        proof = read(backing / arm / "file-home-check.json")
        pair = placement["required_file_backing"]
        by_file = {}
        total = {side: [0, 0] for side in ("device", "host")}
        for row in placement["shards"]:
            name = row["file"]
            metadata = row["header_and_marker_ranges"]
            by_file[name] = {}
            originals, candidates = [], []
            for side, other in (("device", "host"), ("host", "device")):
                old = merged(row[side + "_ranges"])
                remove, add = merged(swapped[side][name]), merged(swapped[other][name])
                pruned = missing(old, remove)
                size = lambda spans: sum(hi - lo for lo, hi in spans)
                assert size(pruned) + size(remove) == size(old)
                new = merged(pruned + add)
                assert size(old) == size(new) == size(pruned) + size(add)
                before, after = [
                    page_bytes(metadata + ranges, 4096) for ranges in (old, new)
                ]
                assert before == row[side + "_tmpfs_page_bytes"]
                if name not in pair:
                    total[side][0] += before
                    total[side][1] += after
                by_file[name][side] = dict(
                    payload_bytes=size(old),
                    baseline_pages_bytes=before,
                    candidate_pages_bytes=after,
                    exchanged_bytes=size(add),
                )
                originals += old
                candidates += new
            assert merged(originals) == merged(candidates)
        for side, (old, _) in total.items():
            assert old == proof["full_model_expected_tmpfs_bytes"][side]
        result[arm] = dict(
            file_backed=pair,
            placement_sha256=sha(placement_path),
            pages=total,
            shards=by_file,
        )
    save(
        output,
        dict(
            checkpoint=frozen["checkpoint"],
            policy_sha256=sha(policy),
            page_size=4096,
            layouts=result,
            scope="Exact union of sparse 4 KiB pages including frozen metadata. Per-shard logical byte counts and the union of host/device payloads are unchanged. Fresh authenticated readback and GPU admission are unmeasured.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("short", "bench", "backing", "policy", "output"):
        parser.add_argument(name, type=Path)
    charge(**vars(parser.parse_args()))
