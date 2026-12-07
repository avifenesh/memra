"""Locate the remaining pageable copies using the pinned serving trace and native byte counters."""

from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
import sys


def analyze(receipt, activity):
    traced = receipt["trace"]["activity"]
    steps = traced["steps"]
    starts = [step["start_ns"] for step in steps]
    selected = [[] for _ in steps]
    digest = sha256()
    footer = False
    with activity.open("rb") as source:
        for line in source:
            digest.update(line)
            assert not footer
            if line.startswith(b"#"):
                assert line.rstrip() == b"# end\tdropped=0\tmalformed=0"
                footer = True
                continue
            low, high, gpu, stream, direction, size, *names = line.rstrip().split(b"\t")
            low, high = int(low), int(high)
            i = bisect_right(starts, low) - 1
            if i < 0 or low >= steps[i]["end_ns"] or steps[i]["arm"] != "pinned":
                continue
            assert gpu == b"0" and low <= high <= steps[i]["end_ns"]
            if b"ink2g_route_kernel" in names[-1] or b"selected_product" in names[-1] or direction == b"1":
                selected[i].append((low, high, int(stream), int(size), names))
    assert footer and digest.hexdigest() == traced["activity_sha256"]
    result = []
    for step, items in zip(steps, selected, strict=True):
        if step["arm"] != "pinned":
            continue
        layers = []
        h2d = []
        for a, b, stream, size, names in sorted(items):
            if b"ink2g_route_kernel" in names[-1]:
                layers.append(dict(router_end=b, stream=stream, products=[]))
            elif b"selected_product" in names[-1]:
                layers[-1]["products"].append((a,b))
            else:
                assert names[-1] == b"memcpy" and names[0] in (b"pinned",b"pageable")
                h2d.append((a, b, stream, size, names[0]))
        assert len(layers) == 48 and all(layer["products"] for layer in layers)
        compute_streams = {layer["stream"] for layer in layers}
        assert len(compute_streams) == 1
        compute = compute_streams.pop()
        # Mark a layer only between its router's end and its final expert product.
        regions = [(layer["router_end"], layer["products"][0][0], layer["products"][-1][1]) for layer in layers]
        ends = [r[0] for r in regions]
        buckets = [dict(bytes=0, calls=0, ns=0, before_first_bytes=0, before_first_ns=0) for _ in layers]
        extra = 0
        for a, b, stream, size, kind in h2d:
            if kind == b"pinned":
                assert stream != compute
                continue
            assert stream == compute
            layer = bisect_right(ends, a)-1
            if layer < 0 or a >= regions[layer][2]:
                extra += size
                continue
            assert b <= regions[layer][2]
            row = buckets[layer]
            row["bytes"] += size
            row["calls"] += 1
            row["ns"] += b-a
            if a < regions[layer][1]:
                assert b <= regions[layer][1]
                row["before_first_bytes"] += size
                row["before_first_ns"] += b-a
        sums = {key:sum(row[key] for row in buckets) for key in buckets[0]}
        counts = step["counters"]
        groups = step["h2d_by_stream_and_source"]
        page, pinned = [[row for row in groups if row["source"] == kind] for kind in ("pageable","pinned")]
        assert len(page) == len(pinned) == 1 and page[0]["bytes"] == sums["bytes"] + extra
        assert page[0]["with_kernels_ms"] == 0 and pinned[0]["bytes"] == counts["pinned_retained_bytes"] + counts["gathered_upload_bytes"]
        remaining = counts["expert_upload_bytes"] - pinned[0]["bytes"]
        overhead = page[0]["bytes"] - remaining
        assert 0 <= overhead < page[0]["bytes"] / 1000
        gb_s = pinned[0]["bytes"] / (1e6 * pinned[0]["active_ms"])
        result.append(dict(position=step["position"], residual_expert_bytes=remaining, pageable_bytes=page[0]["bytes"],
            pageable_copy_ms=page[0]["active_ms"], other_pageable_bytes=overhead, outside_routed_bytes=extra,
            before_first_product_bytes=sums["before_first_bytes"], before_first_product_ms=sums["before_first_ns"]/1e6,
            pinned_GB_s=gb_s, copy_ms_if_delivered_at_pinned_rate=page[0]["bytes"]/(1e6*gb_s), layers=buckets))
    assert len(result) == 3
    return dict(checkpoint=receipt["checkpoint"], package_sha256=receipt["package_sha256"],
        activity_sha256=digest.hexdigest(), steps=result,
        scope="Source kinds, streams, copies and first product boundaries come from the three pinned CUDA markers. The rate substitution assumes equivalent large transfers and excludes any additional host packing or synchronization.")


if __name__ == "__main__":
    report, trace = map(Path, sys.argv[1:])
    print(json.dumps(analyze(json.loads(report.read_bytes()), trace), indent=2))
