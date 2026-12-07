"""Match original and two-part expert transfers in raw CUDA activity records."""
from bisect import bisect_left
from hashlib import sha256
import gzip

PATTERN = ("input","product","output","input","product","output","activate","input","product","output")


def role(symbol):
    for text, name in (("rotateILb1","input"), ("rotateILb0","output"), ("selected_product","product"),
                       ("ink2g_swiglu_kernel","activate")):
        if text in symbol:
            return name
    return None


def read_windows(path, expected_digest, steps):
    windows = [[] for _ in steps]
    digest = sha256()
    footer = False
    stream = gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")
    with stream:
        for line in stream:
            digest.update(line)
            assert not footer
            if line.startswith(b"#"):
                assert line.rstrip() == b"# end\tdropped=0\tmalformed=0"
                footer = True
                continue
            first, stop, gpu, sid, direction, size, *tail = line.rstrip().split(b"\t")
            start = int(first)
            for index, step in enumerate(steps):
                if step["start_ns"] <= start < step["end_ns"]:
                    end = int(stop)
                    assert gpu == b"0" and start <= end <= step["end_ns"]
                    windows[index].append((start, end, int(sid), int(direction), int(size), tail[-1].decode(),
                                          tail[-2].decode() if len(tail) > 1 else None))
                    break
    assert footer and digest.hexdigest() == expected_digest
    return [sorted(rows) for rows in windows]


def layer_activities(history, counters):
    routed = [i for i,r in enumerate(history) if "inkling_router_topk" in r[5] or "ink2g_route_kernel" in r[5]]
    assert len(routed) == 48
    result = []
    for start, end in zip(routed, routed[1:] + [len(history)], strict=True):
        section = history[start:end]
        compute_stream = section[0][2]
        reductions = [r for r in section if r[2] == compute_stream and any(
            symbol in r[5] for symbol in ("ink2g_sum_kernel","ink2g_sum_bf16_kernel","ink2g_sum_indexed_kernel"))]
        assert reductions
        readbacks = [r for r in section if r[3] == 2 and r[4] == 4*8*4 and r[1] <= reductions[0][0]]
        assert len(readbacks) == 1
        ready = readbacks[0][1]
        area = [r for r in section if ready <= r[0] and r[1] <= reductions[-1][0]]
        copies = [r for r in area if r[3] == 1 and r[4] >= 4096]
        native = [r for r in area if role(r[5]) is not None and r[3] == 0]
        assert len(native) and len(native) % len(PATTERN) == 0
        tiles = [native[i:i+len(PATTERN)] for i in range(0, len(native), len(PATTERN))]
        assert all(tuple(role(r[5]) for r in tile) == PATTERN for tile in tiles)
        result.append((ready, copies, tiles))
    all_copies = [copy for _, copies, _ in result for copy in copies]
    assert sum(c[4] for c in all_copies) == counters["expert_upload_bytes"]
    assert len(all_copies) == counters["expert_upload_calls"]
    return result


def predict(layers, geometry):
    totals = dict(multi_expert_copies=0, multi_expert_bytes=0, terminal_banks=0, terminal_down_bytes=0,
                  zero_handoff_saved_ms=0., ten_us_handoff_saved_ms=0.)
    for layer, (ready, copies, tiles) in enumerate(layers):
        plane_sizes = [sum(fields) for fields in geometry["layer_bytes"][layer]]
        assert len(set(plane_sizes)) == 1
        expert = sum(plane_sizes)
        starts = [tile[0][0] for tile in tiles]
        by_tile = [[] for _ in tiles]
        for copy in copies:
            idx = bisect_left(starts, copy[1])
            assert idx < len(tiles)
            by_tile[idx].append(copy)
            if copy[6] == "pinned" and copy[4] > expert:
                assert copy[4] % expert == 0
                totals["multi_expert_copies"] += 1
                totals["multi_expert_bytes"] += copy[4]
        for i, group in enumerate(by_tile):
            if not group:
                continue
            copy = group[-1]
            if copy[6] != "pinned" or copy[4] <= expert:
                continue
            gate_ns = sum(r[1]-r[0] for r in tiles[i][:7])
            gpu_ready = ready if i == 0 else tiles[i-1][-1][1]
            bulk = max(gpu_ready, copy[1]) + gate_ns
            prefix_ready = copy[0] + 2*(copy[1]-copy[0])/3
            early = max(copy[1], max(gpu_ready, prefix_ready) + gate_ns)
            saved = bulk - early
            assert saved >= -1e-5
            totals["terminal_banks"] += 1
            totals["terminal_down_bytes"] += copy[4] // 3
            totals["zero_handoff_saved_ms"] += saved / 1e6
            totals["ten_us_handoff_saved_ms"] += (saved - 10000) / 1e6
    return totals


def match_copies(control, candidate, plane_bytes):
    cursor = 0
    split = []
    for old in control:
        new = candidate[cursor]
        if old[4] == new[4]:
            assert old[6] == new[6]
            cursor += 1
            continue
        down = candidate[cursor+1]
        assert old[6] == new[6] == down[6] == "pinned"
        assert new[2] == down[2] and new[1] <= down[0]
        assert new[4] == 2 * down[4] and old[4] == 3 * down[4]
        assert down[4] % plane_bytes == 0 and down[4] >= 2 * plane_bytes
        split.append((new, down))
        cursor += 2
    assert cursor == len(candidate)
    return split


def compare_windows(path, digest, a, b, geometry):
    raw = read_windows(path, digest, (a,b))
    first, second = (layer_activities(rows, step["counters"]) for rows, step in zip(raw,(a,b),strict=True))
    details = []
    for i, ((_, control, original_tiles), (_, candidate, tiles)) in enumerate(zip(first, second, strict=True)):
        assert len(tiles) == len(original_tiles)
        size, = set(sum(fields) for fields in geometry["layer_bytes"][i])
        for prefix, down in match_copies(control, candidate, size):
            # Timeline intersections measure actual simultaneously executing GPU kernels.
            # In a one-tile layer the overlapped kernels must belong to this bank's consumer.
            overlaps = [max(0, min(down[1],r[1])-max(down[0],r[0])) for tile in tiles for r in tile[:7]]
            if len(tiles) == 1:
                assert prefix[1] <= tiles[0][0][0], "gate read weights still in flight"
                assert down[1] <= tiles[0][7][0], "down read weights still in flight"
            details.append(dict(layer=i, tiles=len(tiles), down_bytes=down[4],
                                prefix_ms=(prefix[1]-prefix[0])/1e6, down_ms=(down[1]-down[0])/1e6,
                                concurrent_gate_up_activation_ms=sum(overlaps)/1e6))
    c = b["counters"]
    assert len(details) == c["early_gate_waves"] > 0 and sum(v["down_bytes"] for v in details) == c["early_down_bytes"]
    return dict(position=a["position"], matched_banks=len(details), matched_down_bytes=c["early_down_bytes"],
                overlap_ms=sum(v["concurrent_gate_up_activation_ms"] for v in details),
                one_tile_overlap_ms=sum(v["concurrent_gate_up_activation_ms"] for v in details if v["tiles"] == 1),
                measured_wall_ms=[a["wall_ms"], b["wall_ms"]], exposed_h2d_ms=[a["h2d_outside_kernels_ms"],b["h2d_outside_kernels_ms"]],
                kernel_ms=[a["kernel_ms"], b["kernel_ms"]], idle_ms=[a["idle_ms"],b["idle_ms"]], banks=details)
