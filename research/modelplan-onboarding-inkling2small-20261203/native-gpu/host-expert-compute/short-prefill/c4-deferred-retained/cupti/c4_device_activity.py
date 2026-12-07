"""Attribute post-benchmark joint decode steps to CUDA kernels, copies and gaps."""

import subprocess
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import file_digest

from kernel_costs import common_time, duration, merged


def capture(engine, sched, proc, dest, cohort, streams):
    last = {s["case"]: s["ids"][-1] for s in streams}
    positions = [
        len(m["tokens"])
        + len(next(s["ids"] for s in streams if s["case"] == m["case"]))
        - 1
        for m in cohort
    ]
    tokens = [last[m["case"]] for m in cohort]
    ordered = sorted(range(len(cohort)), key=lambda i: len(cohort[i]["tokens"]))
    assert len(ordered) == 8
    windows = []
    sizes = (8, 2, 1, 1, 2, 8)
    for rank, slot in enumerate(ordered):
        required = sum(rank < size for size in sizes)
        if positions[slot] + required > cohort[slot]["context"]:
            raise ValueError(f"slot {slot} needs {required} free decode positions")
    for marker, size in enumerate(sizes, 1):
        slots = sorted(ordered[:size])
        pairs = [[slot, tokens[slot]] for slot in slots]

        def tick(pairs=pairs):
            return sched.event(proc, decode_sessions=pairs, segmented_uploads=False)

        event, window = engine.host_trace.mark(proc, dest / "window", marker, tick)
        if event.get("event") != "decoded_sessions" or event["batch"] != pairs:
            raise ValueError(f"unexpected decode result for {pairs}: {event}")
        assert event["starting_positions"] == [positions[s] for s in slots]
        assert (
            len(event["tokens"]) == size
            and event["counters"].get("host_expert_pairs", 0) == 0
        )
        windows.append(
            {
                **window,
                "marker": marker,
                "rows": size,
                "slots": slots,
                "input": pairs,
                "starting_positions": event["starting_positions"],
                "output": event["tokens"],
                "counters": event["counters"],
            }
        )
        for slot, token in zip(slots, event["tokens"], strict=True):
            positions[slot] += 1
            tokens[slot] = token
    return windows


def analyze(dest, windows):
    starts = [v["start_ns"] for v in windows]
    assert all(w["end_ns"] <= s for w, s in zip(windows, starts[1:]))
    work = [defaultdict(list) for _ in starts]
    byte_counts = [Counter() for _ in starts]
    path = dest / "activity.tsv"
    footer = False
    with path.open() as stream:
        for line in stream:
            assert not footer
            if line.startswith("#"):
                assert line.rstrip() == "# end\tdropped=0\tmalformed=0"
                footer = True
                continue
            low, high, gpu, _, direction, length, name = line.rstrip().split("\t")
            lo, hi = int(low), int(high)
            idx = bisect_right(starts, lo) - 1
            if idx < 0 or lo >= windows[idx]["end_ns"]:
                continue
            assert gpu == "0" and lo <= hi <= windows[idx]["end_ns"]
            if name == "memcpy":
                name = "h2d" if direction == "1" else "other_copy"
                byte_counts[idx][name] += int(length)
            work[idx][name].append((lo, hi))
    assert footer
    symbols = sorted(
        {name for items in work for name in items if name not in ("h2d", "other_copy")}
    )
    demangled = subprocess.check_output(["c++filt", *symbols], text=True).splitlines()
    names = dict(zip(symbols, demangled, strict=True))
    rows = []
    for window, items, bytes_ in zip(windows, work, byte_counts, strict=True):
        h2d_events = items.pop("h2d", [])
        h2d = merged(h2d_events)
        other = items.pop("other_copy", [])
        kernels = merged([i for group in items.values() for i in group])
        assert kernels and bytes_["h2d"] >= window["counters"]["expert_upload_bytes"]
        overlap = common_time(kernels, h2d)
        wall = window["end_ns"] - window["start_ns"]
        idle = wall - duration(merged(kernels + h2d + other))
        assert idle >= 0
        costs = [
            {
                "kernel": names[k],
                "calls": len(events),
                "milliseconds": duration(merged(events)) / 1e6,
            }
            for k, events in items.items()
        ]
        rows.append(
            {
                **window,
                "wall_ms": wall / 1e6,
                "kernel_ms": duration(kernels) / 1e6,
                "h2d_ms": duration(h2d) / 1e6,
                "overlap_ms": overlap / 1e6,
                "idle_ms": idle / 1e6,
                "h2d_bytes": bytes_["h2d"],
                "h2d_calls": len(h2d_events),
                "kernels_by_time": sorted(costs, key=lambda v: -v["milliseconds"]),
            }
        )
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"activity_sha256": digest, "steps": rows}
