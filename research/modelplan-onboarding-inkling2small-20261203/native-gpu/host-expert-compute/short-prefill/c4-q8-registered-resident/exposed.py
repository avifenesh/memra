"""Attribute time exposed before expert copies on the fastest measured four-user schedule."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-grouped-retained"))
from idle_by_stage import classify, events


def read(p):
    return json.loads(p.read_bytes())


def analyze():
    folder = SHORT / "c4-q8-joint-resident"
    report = read(folder / "c4-joint-resident.json")
    verify = read(folder / "cuda-verification.json")
    archive = folder / "expert-windows.tsv.gz"
    raw = gzip.decompress(archive.read_bytes())
    proof = read(folder / "expert-window-source.json")
    assert sha256(raw).hexdigest() == verify["windows_sha256"] == proof["extracted"]
    assert (
        sha256(archive.read_bytes()).hexdigest() == proof["archive_sha256"]
        and report["activity"]["activity_sha256"] == verify["full_trace_sha256"]
        and sha256((folder / "c4-joint-resident.json").read_bytes()).hexdigest()
        == verify["report_sha256"]
    )
    history = events(raw)
    sources = {}
    for l in raw.decode().splitlines():
        f = l.split("\t")
        if len(f) == 8 and f[-1] == "memcpy" and f[4] == "1":
            key = tuple(int(f[i]) for i in (0, 1, 3, 5))
            assert key not in sources and f[6] in ("pageable", "pinned")
            sources[key] = f[6]
    results = []
    for step in report["activity"]["steps"]:
        row = classify(step, history, sources)
        breakdown = row["idle_by_next_activity_ms"]
        weights = Counter()
        for stage, vals in breakdown.items():
            for k, ms in vals.items():
                if k in ("expert_pinned", "expert_pageable"):
                    weights[k] += ms
        row["idle_immediately_followed_by_weight_dma_ms"] = dict(weights)
        row["host_gather_ms"] = step["counters"]["gathered_prepare_ns"] / 1e6
        row["host_retained_prepare_ms"] = (
            step["counters"]["pinned_retained_prepare_ns"] / 1e6
        )
        row["temporary_GB"] = step["counters"]["gathered_upload_bytes"] / 1e9
        results.append(row)
    candidates = [
        r
        for r in report["trials"]["resident_first"]["rounds"]
        if r["arm"] == "resident_first"
    ]
    late = [[k["counters"] for k in r["decode_profile"][-30:]] for r in candidates]
    usr = read(folder / "grouped-resident_first-verified.json")
    assert usr["measured_quality_preserved"] and len(late) == 2
    return dict(
        checkpoint=report["checkpoint"],
        report_sha256=verify["report_sha256"],
        trace_sha256=verify["full_trace_sha256"],
        steps=results,
        late_orders=[
            dict(
                temporary_GB=mean(x["gathered_upload_bytes"] for x in order) / 1e9,
                prepare_ms=mean(x["gathered_prepare_ns"] for x in order) / 1e6,
                retained_GB=mean(x["pinned_retained_bytes"] for x in order) / 1e9,
                retained_prepare_ms=mean(x["pinned_retained_prepare_ns"] for x in order)
                / 1e6,
            )
            for order in late
        ],
        scope="Each idle interval contains no observed kernel or copy on either stream. Its next activity locates a gap, while the CPU gather timer measures total preparation, including overlap. These times must not be added as independent savings.",
    )


if __name__ == "__main__":
    result = analyze()
    (HERE / "exposed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        [
            (s["arm"], s["position"], s["idle_immediately_followed_by_weight_dma_ms"])
            for s in result["steps"]
        ]
    )
    print(result["late_orders"])
