"""Measure serial per-slot Q8 attention and price ideal parallel scheduling on the C4 trace."""

import hashlib
import json
from pathlib import Path
import sys


def measure(report, trace_path, workspace):
    activity = report["trace"]["activity"]
    steps = activity["steps"]
    events = [[] for _ in steps]
    digest = hashlib.sha256()
    footer = False
    symbols = {"score": b"ink2g_attn_scores_kernel", "fold": b"ink2g_attn_fold_kernel", "route": b"ink2g_route_kernel"}
    with trace_path.open("rb") as source:
        for line in source:
            digest.update(line)
            assert not footer
            if line.startswith(b"#"):
                assert line.rstrip() == b"# end\tdropped=0\tmalformed=0"
                footer = True
                continue
            start, end, device, stream, kind, _, *tail = line.rstrip().split(b"\t")
            if kind != b"0":
                continue
            roles = [role for role, symbol in symbols.items() if symbol in tail[-1]]
            if not roles:
                continue
            assert len(roles) == 1
            for i, step in enumerate(steps):
                if step["start_ns"] <= int(start) < step["end_ns"]:
                    assert int(start) < int(end) <= step["end_ns"]
                    events[i].append((int(start), int(end), (device, stream), roles[0]))
                    break
    assert footer and digest.hexdigest() == activity["activity_sha256"]
    result = []
    for step, window in zip(steps, events, strict=True):
        ordered = sorted(window)
        assert len(ordered) == 48 * 9 and len({row[2] for row in ordered}) == 1
        assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))
        serial = {"score": 0, "fold": 0}
        longest = dict.fromkeys(serial, 0)
        for start in range(0, len(ordered), 9):
            layer = ordered[start:start + 9]
            assert [row[3] for row in layer] == ["score", "fold"] * 4 + ["route"]
            for role in serial:
                per_slot = [end - begin for begin, end, _, name in layer if name == role]
                serial[role] += sum(per_slot)
                longest[role] += max(per_slot)
        for role, duration in serial.items():
            matching = [k for k in step["kernels_by_time"] if symbols[role].decode() in k["kernel"]]
            assert sum(k["calls"] for k in matching) == 192
            assert abs(duration / 1e6 - sum(k["milliseconds"] for k in matching)) < 1e-6
        scratch = sum(p + 1 for p in step["starting_positions"]) * 48 * 8
        assert 0 < scratch <= workspace
        result.append(dict(arm=step["arm"], position=step["position"], starting_positions=step["starting_positions"],
                           score_ms=serial["score"] / 1e6, fold_ms=serial["fold"] / 1e6,
                           serial_ms=sum(serial.values()) / 1e6, ideal_parallel_ms=sum(longest.values()) / 1e6,
                           scheduling_opportunity_ms=(sum(serial.values()) - sum(longest.values())) / 1e6,
                           full_attention_scratch_bytes=scratch))
    return dict(checkpoint=report["checkpoint"], baseline_package=report["package_sha256"], activity_sha256=digest.hexdigest(),
                attention_workspace_bytes=workspace, current_launches=384, joint_launches_if_eligible=96, steps=result,
                assumption="Per layer the four scores run simultaneously at their original durations, then the four folds do the same. Resources shared between users may change durations. Joint kernel times require a serving trial.")


if __name__ == "__main__":
    report, trace, ready = map(Path, sys.argv[1:])
    workspace = json.loads(ready.read_bytes())["arms"]["q8"]["ready"]["attention_workspace_bytes"]
    print(json.dumps(measure(json.loads(report.read_bytes()), trace, workspace), indent=2))
