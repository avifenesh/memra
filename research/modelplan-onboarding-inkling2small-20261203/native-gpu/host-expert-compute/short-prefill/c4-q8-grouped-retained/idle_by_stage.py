"""Partition observed gaps in CUDA activity at expert-routing and DMA boundaries."""

import gzip
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-cpu-shards"))
from expert_windows import common_time, events, layers, merged


def classify(step, history, sources, users=4):
    lo, hi = step["start_ns"], step["end_ns"]
    records = [row for row in history if lo <= row[0] < hi]
    assert all(row[1] <= hi for row in records)
    active = merged([(row[0], row[1]) for row in records])
    gaps = [(a, b) for a, b in zip([lo] + [b for _, b in active], [a for a, _ in active] + [hi]) if a < b]
    windows = layers(records, users)
    weights = [r for r in records if r[3] == 1 and r[4] >= 4096 and r[-1] == "memcpy"]
    assert sum(r[4] for r in weights) == step["counters"]["expert_upload_bytes"]
    assert len(weights) == step["counters"]["expert_upload_calls"]
    next_events = defaultdict(set)
    copied_bytes = Counter()
    for start, finish, stream, direction, size, name in records:
        kind = "kernel"
        if name == "memcpy" and direction == 1:
            source = sources[start, finish, stream, size]
            copied_bytes[stream, source] += size
            kind = ("expert_" if size >= 4096 else "metadata_") + source
        elif name == "memcpy":
            kind = "other_copy"
        next_events[start].add(kind)
    assert dict(copied_bytes) == {(r["stream"], r["source"]): r["bytes"] for r in step["h2d_by_stream_and_source"]}
    gaps_by_next = defaultdict(list)
    for a, b in gaps:
        kind = "+".join(sorted(next_events[b])) if b < hi else "end_of_grant"
        assert kind
        gaps_by_next[kind].append((a, b))
    spans = []
    previous = lo
    accounted = 0
    for layer in windows:
        route, ready, end = (layer[key] for key in ("route_ns", "route_readback_finished_ns", "last_reduction_ns"))
        spans.extend(((previous, route, "before_route"), (route, ready, "route_and_readback")))
        payload = [r for r in weights if ready <= r[0] < end]
        accounted += len(payload)
        if payload:
            first, last = min(r[0] for r in payload), max(r[1] for r in payload)
            spans.extend(((ready, first, "before_first_expert_copy"), (first, last, "between_first_and_last_expert_copy"),
                          (last, end, "after_last_expert_copy")))
        else:
            spans.append((ready, end, "resident_experts_only"))
        previous = end
    spans.append((previous, hi, "after_final_reduction"))
    assert accounted == len(weights) and all(a <= b for a, b, _ in spans)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    totals = {}
    breakdown = defaultdict(Counter)
    for a, b, label in spans:
        totals[label] = totals.get(label, 0) + common_time(gaps, [(a, b)])
        for kind, intervals in gaps_by_next.items():
            elapsed = common_time(intervals, [(a, b)])
            if elapsed:
                breakdown[label][kind] += elapsed
    total_ns = sum(b - a for a, b in gaps)
    assert sum(totals.values()) == total_ns == round(step["idle_ms"] * 1e6)
    assert all(sum(breakdown[label].values()) == value for label, value in totals.items())
    return dict(arm=step["arm"], position=step["position"], layers=len(windows), weight_copy_calls=len(weights),
                observed_idle_ms=total_ns / 1e6, idle_by_stage_ms={k: v / 1e6 for k, v in totals.items()},
                idle_by_next_activity_ms={stage: {k: v / 1e6 for k, v in group.items()} for stage, group in breakdown.items()})


def analyze():
    raw = gzip.decompress((HERE / "c4-timed-windows.tsv.gz").read_bytes())
    receipt = json.loads((HERE / "c4-timed-windows-source.json").read_bytes())
    verified = json.loads((HERE / "c4-activity-verified.json").read_bytes())
    report = (HERE / "c4-grouped-retained.json").read_bytes()
    assert sha256(raw).hexdigest() == receipt["extracted"] and receipt["full"] == verified["trace_sha256"]
    assert sha256(report).hexdigest() == verified["report_sha256"]
    history = events(raw)
    sources = {}
    for line in raw.decode().splitlines():
        fields = line.split("\t")
        if len(fields) == 8 and fields[-1] == "memcpy" and fields[4] == "1":
            key = tuple(int(fields[i]) for i in (0, 1, 3, 5))
            assert fields[6] in ("pageable", "pinned") and key not in sources
            sources[key] = fields[6]
    windows = [classify(step, history, sources) for step in json.loads(report)["activity"]["steps"]]
    assert len(windows) == 8 and all(w["layers"] == 48 for w in windows)
    return dict(trace_sha256=receipt["full"], windows=windows,
                scope="CUDA activity timestamps from two instrumented short-context grants per arm. "
                      "Gaps have no recorded kernel or copy on either stream. Host-side causes require additional instrumentation.")


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
