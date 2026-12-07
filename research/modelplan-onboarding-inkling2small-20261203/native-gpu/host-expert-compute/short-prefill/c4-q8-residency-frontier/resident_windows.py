"""Identify transfer-limited layers on the two qualified resident-first C4 CUDA grants."""

from pathlib import Path
from hashlib import sha256
import gzip
import json
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from route_budget import events, price_window


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def current():
    parent = SHORT / "c4-q8-joint-resident"
    report_path = parent / "c4-joint-resident.json"
    report = read(report_path)
    proof = read(parent / "cuda-verification.json")
    client = read(parent / "grouped-resident_first-verified.json")
    regions = read(parent / "expert-windows.json")
    source = read(parent / "expert-window-source.json")
    archive = parent / "expert-windows.tsv.gz"
    raw = gzip.decompress(archive.read_bytes())
    assert (
        sha(archive) == source["archive_sha256"]
        and sha256(raw).hexdigest()
        == source["extracted"]
        == proof["windows_sha256"]
        == regions["activity_sha256"]
    )
    assert (
        proof["full_trace_sha256"]
        == source["full"]
        == regions["source_activity_sha256"]
        == report["activity"]["activity_sha256"]
    )
    assert (
        proof["report_sha256"] == sha(report_path) == client["partial_report_sha256"]
        and client["measured_quality_preserved"]
    )
    rate = read(parent / "paired-budget.json")["registered_GB_s"]
    history = events(raw)
    steps = [s for s in report["activity"]["steps"] if s["arm"] == "resident_first"]
    matched = [
        price_window(
            s,
            next(
                w
                for w in regions["windows"]
                if w["marker"] == s["marker"] and w["arm"] == s["arm"]
            ),
            history,
            {"registered_host_copy_replay": rate},
        )
        for s in steps
    ]
    assert len(matched) == 2 and {w["position"] for w in matched} == {34, 36}
    return matched, steps


def study():
    windows, _ = current()
    parent = SHORT / "c4-q8-joint-resident"
    link = read(parent / "paired-budget.json")["registered_GB_s"]
    proof = read(parent / "cuda-verification.json")
    saved = read(HERE / "prefill-first.json")
    rank = {}
    costs = [
        saved["arms"][a]["joint"]["late_input_mean_GB_by_layer"] for a in ["0", "680"]
    ]
    assert all(
        abs(sum(row) - saved["arms"][arm]["joint"]["late_GB"]["mean"]) < 1e-12
        for row, arm in zip(costs, ("0", "680"), strict=True)
    )
    for layer in range(48):
        data = [w["layers"][layer] for w in windows]
        assert all(v["layer"] == layer for v in data)
        exposed = [
            max(0, v["expert_bytes"] / (link * 1e6) - v["routed_kernels_ms"])
            for v in data
        ]
        rank[layer] = dict(
            layer=layer,
            mean_exposed_ideal_copy_ms=mean(exposed),
            markers_exposed_ms=exposed,
            mean_measured_expert_copy_ms=mean(v["weight_copy_ms"] for v in data),
            mean_measured_routed_kernel_ms=mean(v["routed_kernels_ms"] for v in data),
            historical_mean_saved_MB=(costs[0][layer] - costs[1][layer]) * 1000,
        )
    ordered = sorted(rank.values(), key=lambda r: -r["mean_exposed_ideal_copy_ms"])
    selected = ordered[:8]
    historical = sorted(rank.values(), key=lambda r: -r["historical_mean_saved_MB"])
    overlap = sorted(
        {r["layer"] for r in historical[:8]} & {r["layer"] for r in selected}
    )
    excess = sum(r["mean_exposed_ideal_copy_ms"] for r in ordered)
    assert (
        abs(
            excess
            - mean(
                w["optimistic_step_ms"]["registered_host_copy_replay"]
                - w["kernel_only_ms"]
                for w in windows
            )
        )
        < 1e-8
    )
    return dict(
        checkpoint=proof["checkpoint"],
        report_sha256=proof["report_sha256"],
        trace_sha256=proof["full_trace_sha256"],
        historical_placement_sha256=sha(HERE / "prefill-first.json"),
        link_GB_s=link,
        mean_exposed_ideal_copy_ms=excess,
        current_ideal_layer_local_ms=mean(
            w["optimistic_step_ms"]["registered_host_copy_replay"] for w in windows
        ),
        current_ideal_layer_local_aggregate_tok_s=4000
        / mean(w["optimistic_step_ms"]["registered_host_copy_replay"] for w in windows),
        top8_share_percent=100
        * sum(r["mean_exposed_ideal_copy_ms"] for r in selected)
        / excess,
        top8_current_trace=[r["layer"] for r in selected],
        top8_historical_native_savings=[r["layer"] for r in historical[:8]],
        overlapping_layers=overlap,
        layers=ordered,
        scope="Two qualified resident-first grants. Exposed ideal copy time is max(0, layer bytes / measured bulk rate minus observed routed kernel time). This grants perfect within-layer overlap and excludes CPU, launch and queue time. The independent archived 426-to-1106-slot deltas cover 33 correlated route schedules. Intersecting rankings describes agreement only. Actual candidate step times require matching live token IDs, layer bytes and prospective serving measurements.",
    )


if __name__ == "__main__":
    d = study()
    path = HERE / "resident-layer-targets.json"
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(d, indent=2) + "\n")
    tmp.replace(path)
    print(
        {
            k: d[k]
            for k in [
                "mean_exposed_ideal_copy_ms",
                "current_ideal_layer_local_aggregate_tok_s",
                "top8_share_percent",
                "top8_current_trace",
                "top8_historical_native_savings",
                "overlapping_layers",
            ]
        }
    )
