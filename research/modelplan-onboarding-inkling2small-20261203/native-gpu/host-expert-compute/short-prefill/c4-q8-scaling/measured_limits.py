"""Report conditional transfer limits and measured GPU interval coverage for Q8/Q8 decode."""

import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def traffic(rows, step_bytes, tok_s, rates):
    assert rows in (1, 4) and step_bytes > 0 and tok_s > 0
    volume = step_bytes / 1e9
    step_ms = 1000 * rows / tok_s
    return dict(tokens_per_step=rows, mean_expert_GB_per_step=volume, observed_tok_s=tok_s,
                observed_ms_per_step=step_ms, observed_expert_GB_per_wall_second=1000*volume/step_ms,
                transfer_only={name: dict(copy_ms=1000*volume/rate, tok_s=rows*rate/volume)
                               for name, rate in rates.items()})


def joint_round(row, rates):
    count = row["full_width_continuation_steps"]
    assert count == 30 and row["peak_clients"] == 4
    return dict(traffic(4, row["late_expert_upload_bytes"] / count, row["continuation_aggregate_tok_s"], rates),
                arm=row.get("arm", "default"), median_ttft_s=row["ttft_p50_s"],
                generated_ids_match=row["matched_ids"], late_cpu=row.get("late_cpu"))


def profile(step):
    wall, kernel, h2d, overlap, idle = (step[k] for k in ("wall_ms", "kernel_ms", "h2d_ms", "overlap_ms", "idle_ms"))
    assert wall > 0 and h2d > 0 and 0 <= overlap <= min(kernel, h2d)
    other = wall - kernel - h2d + overlap - idle
    assert other >= -1e-6
    return dict(arm=step["arm"], position=step["position"], case=step.get("case"),
                differing_reference_counters=step.get("differing_reference_counters"), wall_ms=wall,
                h2d_bytes=step["h2d_bytes"], copy_active_GB_s=step["h2d_bytes"] / (h2d*1e6),
                kernel_only_ms=kernel-overlap, copy_only_ms=h2d-overlap, concurrent_ms=overlap,
                other_copy_only_ms=max(0., other), device_idle_ms=idle,
                perfect_kernel_copy_overlap_floor_ms=max(kernel, h2d),
                busiest_kernels=step["kernels_by_time"][:5], host_driver_calls=step["driver_apis"][:5])


def report():
    sources = {}

    def read(path):
        raw = path.read_bytes()
        sources[str(path.relative_to(SHORT))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    budget = read(HERE / "target-budget.json")
    registered = read(SHORT / "transport/report.json")
    assert registered["package_sha256"] == read(SHORT / "transport/job.json")["package_sha256"]
    assert registered["link"] == f'{budget["gpu"]["name"]}, 5, 16'
    rates = dict(pcie_line_rate=budget["line_rate_GB_s"], registered_host_copy_replay=max(
        registered["arms"][name]["end_to_end_gb_s"] for name in ("registered-8", "registered-16")),
        historical_eight_user_copy_active=budget["historical_copy_active_GB_s"])
    assert 0 < rates["historical_eight_user_copy_active"] < rates["registered_host_copy_replay"] < rates["pcie_line_rate"]
    solo, joint = budget["single"], budget["four"]
    control = read(SHORT / "kv-c4-k8v5/kv-serving.json")
    assert control["checkpoint"] == budget["checkpoint"] and budget["gpu"]["uuid"] in control["gpu"]
    cases = dict(historical_early_solo=traffic(1, solo["early_11_GB_per_step"]*1e9, solo["early_11_measured_tok_s"], rates),
                 historical_late_four=[joint_round(row, rates) for row in control["arms"]["q8"]["rounds"]])
    result = dict(checkpoint=budget["checkpoint"], cache=budget["cache"], gpu=budget["gpu"], rates_GB_s=rates,
                  source_sha256=sources, cases=cases, milestones={})
    for width, target, volume in ((1, 40, solo["early_11_GB_per_step"]), (4, 100, joint["measured_late_GB_per_step"])):
        result["milestones"][f"c{width}"] = dict(tok_s=target, budget_ms=1000*width/target,
            current_expert_GB_per_step=volume,
            allowable_expert_GB_per_step={name: rate*width/target for name, rate in rates.items()},
            minimum_traffic_reduction_fraction={name: max(0., 1-rate*width/(target*volume)) for name, rate in rates.items()})
    scaling = HERE / "c4-cold-experts.json"
    projections = SHORT / "c4-q8-projections/c4-cold-router.json"
    for path in (scaling, projections):
        if not path.exists():
            continue
        run = read(path)
        assert run["cache"] == "q8" and run["checkpoint"] == budget["checkpoint"] and run["gpu"] == control["gpu"]
        assert run["package_sha256"] == read(path.parent / "job.json")["package_sha256"]
        if path == scaling:
            result["same_load_phase"] = run["phase"]
            cases["same_load_four"] = [joint_round(r, rates) for r in run["rounds"]]
            cases["same_load_solo"] = []
            for row in run["solo"]:
                late = row["steps"][-30:]
                assert len(late) == 30 and len(row["steps"]) == 63
                summary = dict(case=row["case"], ttft_s=row["ttft_s"],
                               generated_ids_match=row["ids_match_control"], late_tok_s=30/row["late_seconds"])
                if all("expert_upload_bytes" in s["counts"] for s in late):
                    summary.update(traffic(1, mean(s["counts"]["expert_upload_bytes"] for s in late), summary["late_tok_s"], rates))
                cases["same_load_solo"].append(summary)
        else:
            result["projection_phase"] = run["phase"]
            cases["projection_four"] = [joint_round(r, rates) for r in run.get("trial", {}).get("rounds", [])]
            trace = run.get("trace", {})
            result["projection_trace"] = dict(error=trace.get("error"), steps=[
                profile(s) for s in trace.get("activity", {}).get("steps", [])])
    single_trace = SHORT / "c1-q8-trace/c1-trace.json"
    if single_trace.exists():
        run = read(single_trace)
        assert run["cache"] == "q8" and run["gpu"] == control["gpu"] and run["checkpoint"] == budget["checkpoint"]
        assert run["package_sha256"] == read(single_trace.parent/"job.json")["package_sha256"]
        result["single_trace"] = dict(phase=run["phase"], steps=[profile(s) for s in run.get("activity", {}).get("steps", [])])
    result["scope"] = ("Short prompts, one decode grant emits one token per active client. Solo historical traffic "
                       "covers the first 11 steps. Four-user traffic and same-load solo traffic cover the last 30. "
                       "Transfer-only rates assume the stated bytes and bandwidth, perfect overlap, and no additional "
                       "limiting work. Registered replay used already-registered memory and real copy sizes. "
                       "CUPTI interval accounting is restricted to the captured positions; device idle includes host work.")
    return result


if __name__ == "__main__":
    output = HERE / "measured-limits.json"
    with NamedTemporaryFile("w", dir=HERE, delete=False) as temp:
        json.dump(report(), temp, indent=2)
        temp.write("\n")
    Path(temp.name).replace(output)
