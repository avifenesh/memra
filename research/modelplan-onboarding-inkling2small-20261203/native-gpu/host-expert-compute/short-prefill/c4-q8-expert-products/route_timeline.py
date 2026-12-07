"""Locate exposed uploads and GPU gaps relative to the 48 routers in a serving step."""

from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys


def partition(step, events):
    layers = []
    for start, end, _, symbol in sorted(events):
        if b"ink2g_route_kernel" in symbol:
            layers.append([end, None, None])
        if b"selected_product" in symbol:
            layer = layers[-1]
            assert start >= layer[0]
            if layer[1] is None:
                layer[1] = start
            layer[2] = end
    assert len(layers) == 48 and all(a <= b < c for a, b, c in layers)
    starts = [step["start_ns"]]
    phases = ["outside_routed_products"]
    owners = [None]
    for layer, (router_end, first_product, last_product) in enumerate(layers):
        assert starts[-1] < router_end
        starts.extend((router_end, first_product, last_product))
        phases.extend(("after_router_before_first_product", "first_to_last_product", "outside_routed_products"))
        owners.extend((layer, layer, None))
    # Count each nanosecond once in its region, including device-copy overlaps.
    changes = defaultdict(Counter)
    for tick in [*starts, step["end_ns"]]:
        changes[tick]
    for begin, end, kind, _ in events:
        changes[begin][kind] += 1
        changes[end][kind] -= 1
    clocks = sorted(changes)
    assert clocks[0] == step["start_ns"] and clocks[-1] == step["end_ns"]
    regions = defaultdict(Counter)
    layer_times = [Counter() for _ in layers]
    active = Counter()
    for begin, end in zip(clocks, clocks[1:]):
        active.update(changes[begin])
        assert min(active.values(), default=0) >= 0
        span = end - begin
        index = bisect_right(starts, begin) - 1
        counts = Counter()
        counts["wall"] += span
        if active["kernel"]:
            counts["kernel"] += span
        if active["h2d"]:
            counts["h2d"] += span
            counts["h2d_with_kernel" if active["kernel"] else "h2d_exposed"] += span
        if not active.total():
            counts["idle"] += span
        regions[phases[index]].update(counts)
        if owners[index] is not None:
            layer_times[owners[index]].update(counts)
    active.update(changes[clocks[-1]])
    assert not any(active.values())
    archived = {"wall": "wall_ms", "kernel": "kernel_ms", "h2d": "h2d_ms", "idle": "idle_ms",
                "h2d_with_kernel": "overlap_ms", "h2d_exposed": "h2d_outside_kernels_ms"}
    for key, old in archived.items():
        assert abs(sum(region[key] for region in regions.values()) / 1e6 - step[old]) < 1e-6
    by_region = {phase: {key: times[key] / 1e6 for key in archived} for phase, times in regions.items()}
    by_layer = [{key: times[key] / 1e6 for key in archived} for times in layer_times]
    for key in archived:
        assert abs(sum(row[key] for row in by_layer) - sum(row[key] for name, row in by_region.items()
                                                           if name != "outside_routed_products")) < 1e-6
    return dict(regions_ms=by_region, routed_layers_ms=by_layer)


def measure(report, trace):
    activity = report["trace"]["activity"]
    steps = activity["steps"]
    starts = [s["start_ns"] for s in steps]
    assert all(s["end_ns"] <= following for s, following in zip(steps, starts[1:]))
    digest = sha256()
    windows = [[] for _ in steps]
    footer = False
    with trace.open("rb") as source:
        for line in source:
            digest.update(line)
            assert not footer
            if line.startswith(b"#"):
                assert line.rstrip() == b"# end\tdropped=0\tmalformed=0"
                footer = True
                continue
            low, high, device, _, direction, _, *tail = line.rstrip().split(b"\t")
            start, end = int(low), int(high)
            idx = bisect_right(starts, start) - 1
            if idx < 0 or start >= steps[idx]["end_ns"]:
                assert idx + 1 == len(starts) or end <= starts[idx + 1]
                continue
            assert device == b"0" and start <= end <= steps[idx]["end_ns"]
            kind = "kernel" if tail[-1] != b"memcpy" else "h2d" if direction == b"1" else "other_copy"
            windows[idx].append((start, end, kind, tail[-1]))
    assert footer and digest.hexdigest() == activity["activity_sha256"]
    return dict(checkpoint=report["checkpoint"], package_sha256=report["package_sha256"], activity_sha256=digest.hexdigest(),
                scope="Device-timestamp regions. Exposed H2D is H2D outside any kernel. Idle excludes every recorded kernel and copy. A region identifies when activity happens and does not establish its host-side cause.",
                steps=[dict(arm=s["arm"], position=s["position"], **partition(s, w))
                       for s, w in zip(steps, windows, strict=True)])


if __name__ == "__main__":
    report, trace = map(Path, sys.argv[1:])
    print(json.dumps(measure(json.loads(report.read_bytes()), trace), indent=2))
