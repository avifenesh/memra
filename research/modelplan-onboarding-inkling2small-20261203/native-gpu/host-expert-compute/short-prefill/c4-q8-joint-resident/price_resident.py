"""Charge two measured grants to split layers, unchanged layers, and the rest of the step."""

from pathlib import Path
from statistics import mean
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "expert-product-layout/serving-widths"))
from profile_shapes import capture, read, digest


def run():
    arms = ["grouped", "resident_first"]
    report = read(HERE / "c4-joint-resident.json")
    profile = read(HERE / "expert-windows.json")
    cupti = read(HERE / "cuda-verification.json")
    http = read(HERE / "grouped-resident_first-verified.json")
    assert (
        report["phase"] == "complete"
        and profile["source_activity_sha256"]
        == cupti["full_trace_sha256"]
        == report["activity"]["activity_sha256"]
        and cupti["report_sha256"]
        == http["partial_report_sha256"]
        == digest(HERE / "c4-joint-resident.json")
    )
    shapes = {
        arm: capture(
            HERE,
            "c4-joint-resident.json",
            "expert-windows",
            "expert-window-source.json",
            arm,
        )
        for arm in arms
    }
    prior = read(
        HERE.parent / "expert-product-layout/serving-widths/grouped-shapes.json"
    )
    indices = (
        "expert_upload_bytes",
        "expert_cache_hits",
        "expert_cache_misses",
        "gathered_upload_bytes",
        "pinned_retained_bytes",
    )
    old = read(HERE.parent / "c4-q8-joint-shortlist/c4-joint-shortlist.json")
    baseline = next(
        r
        for r in old["trials"]["joint-to-joint_shortlist_decay"]["rounds"]
        if r["arm"] == prior["arm"]
    )
    for rnd in report["trials"]["resident_first"]["rounds"]:
        assert all(
            x["positions"] == y["positions"]
            and all(x["counters"].get(k, 0) == y["counters"].get(k, 0) for k in indices)
            for x, y in zip(
                rnd["decode_profile"], baseline["decode_profile"], strict=True
            )
        )
    pairs = []
    for i, p in enumerate(cupti["pairs"]):
        pos = p["position"]
        fresh = [shapes[a]["steps"][i] for a in arms]
        prev = prior["steps"][i]
        assert all(s["position"] == pos for s in [prev, *fresh])
        intervals = [
            next(
                s for s in profile["windows"] if s["position"] == pos and s["arm"] == a
            )
            for a in arms
        ]
        totals = {}
        for l in range(48):
            old_layer = prev["layers"][l]
            s, t = [x["layers"][l] for x in fresh]
            widths = [[k["pairs"] for k in x["tiles"]] for x in [old_layer, s, t]]
            assert (
                widths[0] == widths[1]
                and old_layer["expert_bytes"] == s["expert_bytes"] == t["expert_bytes"]
            )
            changed = widths[1] != widths[2]
            if changed:
                assert (
                    widths[1] == [32] and len(widths[2]) == 2 and sum(widths[2]) == 32
                )
            bucket = totals.setdefault(
                "split" if changed else "unchanged",
                dict(layers=[], control=[0.0] * 4, candidate=[0.0] * 4),
            )
            bucket["layers"].append(l)
            for side, window in zip(("control", "candidate"), intervals, strict=True):
                region = window["layers"][l]
                assert region["layer"] == l
                values = [
                    region["until_last_reduction_ms"],
                    region["kernel_ms"],
                    region["H2D_ms"] - region["overlap_ms"],
                    region["idle_ms"],
                ]
                for j, val in enumerate(values):
                    bucket[side][j] += val
        assert len(totals["split"]["layers"]) == p["candidate"]["split_layers"]
        keys = ("expert_region_wall_ms", "kernel_ms", "exposed_h2d_ms", "idle_ms")
        for row in totals.values():
            row["candidate_minus_control"] = dict(
                zip(
                    keys,
                    (
                        b - a
                        for a, b in zip(row["control"], row["candidate"], strict=True)
                    ),
                    strict=True,
                )
            )
            row["control"] = dict(zip(keys, row["control"], strict=True))
            row["candidate"] = dict(zip(keys, row["candidate"], strict=True))
        for side, w in zip(("control", "candidate"), intervals, strict=True):
            assert (
                abs(
                    sum(v[side]["expert_region_wall_ms"] for v in totals.values())
                    - w["expert_intervals_ms"]
                )
                < 1e-8
            )
        rest = (
            intervals[1]["remaining_intervals_ms"]
            - intervals[0]["remaining_intervals_ms"]
        )
        actual = intervals[1]["whole_grant_ms"] - intervals[0]["whole_grant_ms"]
        assert (
            abs(
                sum(
                    v["candidate_minus_control"]["expert_region_wall_ms"]
                    for v in totals.values()
                )
                + rest
                - actual
            )
            < 1e-8
        )
        pairs.append(
            dict(
                position=pos,
                whole_ms_change=actual,
                other_regions_ms_change=rest,
                timing_by_layer_group=totals,
            )
        )
    ms = mean(p["candidate"]["kernel_ms"] for p in cupti["pairs"])
    traffic = mean(
        r["mean_counters"]["expert_upload_bytes"]
        for r in http["native_late_grants"]
        if r["arm"] == "resident_first"
    )
    link = read(HERE.parent / "c4-q8-joint-shortlist/qualified-limits.json")["arms"][
        "joint_shortlist_decay"
    ]["host_copy"]["registered_host_copy_replay"]["rate_GB_s"]
    return dict(
        checkpoint=report["checkpoint"],
        package_sha256=report["package_sha256"],
        report_sha256=cupti["report_sha256"],
        trace_sha256=cupti["full_trace_sha256"],
        matched_native_grants_per_burst=63,
        older_control_matched_width_layers=96,
        mean_kernel_only_ms=ms,
        serial_kernel_only_aggregate_tok_s=4000 / ms,
        mean_late_host_bytes=traffic,
        registered_GB_s=link,
        registered_copy_only_ms=traffic / (link * 1e6),
        pairs=pairs,
        scope="Two separate instrumented C4 grants. The sum of routed interval deltas and all remaining intervals reconstructs each measured wall delta. Different layers in a grant may interact. Timing differences record the particular run.",
    )


if __name__ == "__main__":
    result = run()
    (HERE / "paired-budget.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        [
            (
                p["position"],
                p["timing_by_layer_group"]["split"]["candidate_minus_control"],
                p["timing_by_layer_group"]["unchanged"]["candidate_minus_control"],
            )
            for p in result["pairs"]
        ]
    )
