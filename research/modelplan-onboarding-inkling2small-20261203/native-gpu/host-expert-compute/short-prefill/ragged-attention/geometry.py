"""Recover the observed traffic, launches and session sizes used to choose this trial."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


def geometry(trace, panel, previous):
    raw = trace.read_bytes()
    lines = raw.decode().splitlines()
    assert lines.pop() == "# end\tdropped=0\tmalformed=0"
    events = sorted((int(lo), int(hi), int(direction), int(size), name, gpu, stream)
                    for lo, hi, gpu, stream, direction, size, name in (x.split("\t") for x in lines))
    assert len({e[5:] for e in events}) == 1 and all(a[1] <= b[0] for a, b in zip(events, events[1:]))
    report = json.loads(previous.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == report["activity_sha256"]
    layers, gaps, sizes = [], defaultdict(list), Counter()
    attn = {}
    for symbol in ("ink2g_attn_scores_kernel", "ink2g_attn_fold_kernel"):
        hits = [e for e in events if symbol in e[4]]
        assert len(hits) == 384
        attn[symbol] = {"calls": len(hits), "milliseconds": sum(e[1] - e[0] for e in hits) / 1e6}
    for i, e in enumerate(events):
        if e[2:5] != (2, 256, "memcpy"):
            continue
        assert "ink2g_route_kernel" in events[i - 1][4]
        start = i + 1
        end = start
        while events[end][2] == 1 and events[end][4] == "memcpy":
            end += 1
        assert "rotate" in events[end][4]
        seq = events[start:end]
        idle = 0
        for a, b in zip(seq, seq[1:]):
            delta = b[0] - a[1]
            gaps[a[3]].append(delta)
            idle += delta
        sizes.update(s[3] for s in seq)
        layers.append({"layer": len(layers), "bytes": sum(s[3] for s in seq), "calls": len(seq),
                       "between_copies_ms": idle / 1e6})
    old = report["route_uploads"]["totals"]
    assert len(layers) == 48 and sum(sizes.values()) == old["calls"]
    assert sum(size * count for size, count in sizes.items()) == old["bytes"]
    assert abs(sum(sum(g) for g in gaps.values()) / 1e6 - old["between_copies_ms"]) < 1e-8
    inputs = json.loads(panel.read_bytes())
    return {"checkpoint": inputs["revision"], "source_commit": "04c32a6829d5d5c0822015ef7de4bd4b96e42a91",
            "capture_sha256": report["activity_sha256"], "model_package_sha256": report["package_sha256"],
            "input_panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(), "captured_decode_steps": 1,
            "panel": [{"case": m["case"], "prompt": len(m["tokens"]), "capacity": m["context"]}
                      for m in inputs["members"]],
            "attention": attn, "upload_size_histogram": sizes,
            "gaps_after_copy_size": {size: {"gaps": len(v), "milliseconds": sum(v) / 1e6}
                                     for size, v in sorted(gaps.items())}, "routed_layers": layers}


if __name__ == "__main__":
    print(json.dumps(geometry(*(Path(p) for p in sys.argv[1:])), indent=2))
