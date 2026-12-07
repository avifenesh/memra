"""Test deferred retained-expert uploads at C4 on a single, warm K8/V5 model load."""

from pathlib import Path
import os
import subprocess
import time

import transfer_trace
from cache_control import POSITIONS, load_mixed
from gather_affinity import observe_workers
from host_budget_serving import http_burst, layout
from placement_trial import snapshot
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha
from visit_serving import Admission, summarize


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    protocol = read(here / "armed.json")
    parent = read(here / "parent-result.json")
    baseline = parent["arms"]["k8v5"]
    assert parent["checkpoint"] == common["checkpoint"] and parent["gpu"] == common["gpu"]
    assert parent["phase"] == "complete" and parent["protocol_sha256"] == sha(here / "armed.json")
    assert parent["build"]["binary_sha256"] == sha(here / "visit-retention.native")
    ref = read(here / "serving-reference.json")
    assert parent["placement_sha256"] == ref["placement_sha256"] and parent["policy_sha256"] == ref["policy_sha256"]
    verified_grants(here, members, 2304, joint=True)
    indexed = {m["case"]: m for m in members}
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    members = [dict(indexed[n], context=c) for n, c in zip(protocol["cases"], contexts, strict=True)]
    assert len(members) == len(contexts) == 4 and sum(len(m["tokens"]) for m in members) == 795
    forced = {m["case"]: ref["control_ids"][m["case"]] for m in members}
    ids = baseline["rounds"][0]["generated_ids"]
    grants = [[[s, 0, len(m["tokens"])] for s, m in enumerate(members)]]
    path = out / "c4-retained.json"
    result = dict(package_sha256=common["package_sha256"], parent_sha256=parent["package_sha256"],
                  gpu=common["gpu"], baseline_result_sha256=sha(here / "parent-result.json"),
                  checkpoint=common["checkpoint"], policy_sha256=ref["policy_sha256"], cache="k8v5",
                  concurrency=len(members), phase="loading", rounds=[])
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    save(path, result)
    with layout(here, dest, "control", engine, loader, model, "host-budget-long") as (spec, _):
        (dest / "runtime/cache-format").write_text("k8v5")
        try:
            probe, env = transfer_trace.prepare(here, dest)
        except (OSError, subprocess.SubprocessError) as exc:
            probe, env = {"verified": False, "error": str(exc)}, {}
        result["transfer_trace"] = {"probe": probe}
        load = load_mixed(cfg, loader, model, spec, prices[str(width)], dest, width, contexts)
        windows = []
        with transfer_trace.loaded(load, env) as proc:
            assert sha(Path("/proc") / str(proc.pid) / "exe") == parent["build"]["binary_sha256"]
            if env and not (dest / "trace-start.loaded").exists():
                result["transfer_trace"]["error"] = "Native loader did not load the deferred trace library"
                env = {}
            assert not (dest / "trace-start.active").exists()
            ready = read(dest / "ready.json")["ready"]
            for field in ("fixed_experts", "session_contexts", "session_state_bytes", "full_kv_format", "window_kv_format",
                          "shared_expert_upload_bytes", "normalization_workspace_bytes", "expert_preload_bytes"):
                assert ready[field] == baseline["ready"][field], field
            options = old.Options(proc, 64, "overlap_gather", True, 0)
            modes = {"immediate": "overlap_gather", "deferred": "overlap_gather_deferred_retained"}
            clients = {key: Admission(options, "visit_retained_wave", segmented_uploads=False, decode_transfer=value)
                       for key, value in modes.items()}
            result["phase"] = "quality"
            save(path, result)
            base_heads, _ = quality(clients["immediate"], sched, members, grants, forced, positions=POSITIONS)
            next_heads, _ = quality(clients["deferred"], sched, members, grants, forced, positions=POSITIONS)
            delta = differences(base_heads, next_heads)
            assert len(delta) == len(baseline["heads"]) == 28
            result["exact_logits"] = sum(d["fp32_exact"] for d in delta.values())
            result["argmax_matches"] = sum(d["argmax_equal"] for d in delta.values())
            result["baseline_reproduced"] = all(d["sha256"] == baseline["heads"][k]["sha256"]
                                                for k, d in differences(base_heads, base_heads).items())
            result["logits"] = delta
            observer = observe_workers(proc.pid, snapshot(proc.pid))
            order = ("immediate", "deferred", "immediate", "deferred", "deferred", "immediate")
            for i, mode in enumerate(order):
                result["phase"] = "warmup" if i < 2 else "timing"
                save(path, result)
                row = http_burst(here, dest / f"{i}-{mode}", dict(arm=mode, profile_gather=True), sched, clients[mode],
                                 step, members, ids, width, 64, observe_prompt=observer if i >= 2 else None)
                if i < 2:
                    continue
                summary = summarize(row, members, output_tokens=64, prefix_tokens=34)
                assert row["physical_slots"] == summary["peak_clients"] == 4
                lengths = {row["users"][m["case"]]["slot"]: len(m["tokens"]) for m in members}
                late = [event["counts"] for batch, event in zip(row["decode_grants"], row["decode_steps"], strict=True)
                        if len(batch) == 4 and all(pos - lengths[slot] >= 33 for slot, pos in batch)]
                deferred = sum(event.get("deferred_retained_bytes", 0) for event in late)
                result["rounds"].append(dict(arm=mode, **summary, deferred_bytes=deferred,
                                             expert_upload_bytes=sum(event["expert_upload_bytes"] for event in late),
                                             upload_calls=sum(event["expert_upload_calls"] for event in late),
                                             prompt_cpu=[g["native_process_profile"] for g in row["grants"]],
                                             workload_sha256=sha(dest / f"{i}-{mode}" / "http-workload.json"),
                                             client_sha256=row["client_turns_sha256"]))
                save(path, result)
            from copy_loop import measure as measure_copy

            def publish_copy(study):
                result["phase"] = "copy_loop"
                result["copy_loop"] = study
                save(path, result)

            measure_copy(here, dest, proc, old, sched, step, members, ids, forced, grants,
                         width, baseline, observer, publish_copy)
            # Close the timed HTTP windows before exercising the independent CPU worker pools.
            from host_gather_profile import measure
            fixture = read(here / "host-gather-fixture.json")
            assert fixture["checkpoint"] == common["checkpoint"] and fixture["policy_sha256"] == ref["policy_sha256"]
            four = list(common["gather_cpus"])
            extra = sorted(os.sched_getaffinity(0) - set(four) - set(common["expert_cpus"]))[:4]
            assert len(four) == len(extra) == 4
            result["phase"] = "cpu_profile"
            save(path, result)
            cpu = measure(here / "host-gather.so", model.MODEL, fixture["sample"], four + extra)
            assert cpu["sample"] == fixture["sample"] and cpu["sample_bytes"] == fixture["sample_bytes"]
            result["sponsored_cpu_gather"] = dict(
                cpu_masks=cpu["cpu_masks"], sample_bytes=cpu["sample_bytes"], blocks=cpu["blocks"],
                totals=cpu["totals"], bytes_verified=cpu["payloads_verified_before_and_after"],
                method_sha256=sha(here / "host_gather_profile.py"), fixture_sha256=sha(here / "host-gather-fixture.json"),
                library_sha256=sha(here / "host-gather.so"),
                scope="CPU preparation after every serving timing, warm actual model mappings and ordinary host destination buffers.",
            )
            if env:
                assert not (dest / "trace-start.active").exists() and not (dest / "activity.tsv").exists()
                result["phase"] = "transfer_trace"
                save(path, result)
                try:
                    windows = transfer_trace.capture(proc, dest, sched, clients, members, ids,
                                                     baseline["rounds"][0]["decode_profile"])
                    save(dest / "transfer-windows.json", windows)
                except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as exc:
                    result["transfer_trace"]["error"] = f"{type(exc).__name__} during capture: {exc}"
        if windows:
            try:
                result["transfer_trace"]["activity"] = transfer_trace.report(dest, windows)
            except (AssertionError, KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
                result["transfer_trace"]["error"] = f"{type(exc).__name__} during analysis: {exc}"
    rounds = result["rounds"]
    assert len({row["workload_sha256"] for row in rounds}) == 1
    pairs = [(rounds[0], rounds[1]), (rounds[3], rounds[2])]
    result["paired_decode_speedup"] = [b["continuation_aggregate_tok_s"] / a["continuation_aggregate_tok_s"] for a, b in pairs]
    result["paired_ttft_p50_speedup"] = [a["ttft_p50_s"] / b["ttft_p50_s"] for a, b in pairs]
    result["paired_ttft_p95_speedup"] = [a["ttft_p95_s"] / b["ttft_p95_s"] for a, b in pairs]
    result["paired_whole_burst_speedup"] = [b["end_to_end_aggregate_tok_s"] / a["end_to_end_aggregate_tok_s"] for a, b in pairs]
    result["verified_exercise"] = all(a["deferred_bytes"] == 0 and b["deferred_bytes"] > 0 for a, b in pairs)
    result["quality_preserved"] = (result["baseline_reproduced"] and result["exact_logits"] == 28
                                   and all(row["matched_ids"] for row in rounds))
    result["full_width"] = all(row["full_width_continuation_steps"] == 30 for row in rounds)
    result["phase"] = "complete"
    save(path, result)
