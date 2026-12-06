"""Measure two causal retention schedules at C4 on the same loaded K8/V5 checkpoint."""

import time
from pathlib import Path

from cache_control import POSITIONS, load_mixed
from gather_affinity import observe_workers
from host_budget_serving import http_burst, layout
from placement_trial import snapshot
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha

from visit_serving import Admission, summarize


def cold_start(sched, proc, token):
    # Existing single-session protocol clears every layer's mutable expert slots. Keep
    # fills off for this single untimed prefill and discard its session state afterwards.
    event = sched.event(
        proc,
        session=0,
        tokens=[token],
        max_tokens=0,
        stream=False,
        cold_decode_cache=True,
        decode_cache=False,
    )
    assert (
        event["event"] == "done"
        and event["prompt_tokens"] == 1
        and event["tokens"] == []
    )
    sched.reset(proc, 0)


def run(
    here,
    out,
    common,
    engine,
    cfg,
    loader,
    model,
    prices,
    sched,
    step,
    old,
    members,
    *,
    layout_arm="control",
    expected_layout=None,
    measured_order=("four_grants", "decayed", "decayed", "four_grants"),
):
    protocol = read(here / "armed.json")
    parent = read(here / "parent-result.json")
    build = read(here / "cache-build.json")
    ref = read(here / "serving-reference.json")
    baseline = parent["arms"]["k8v5"]
    assert parent["phase"] == "complete" and parent["protocol_sha256"] == sha(
        here / "armed.json"
    )
    for k in ("checkpoint", "gpu"):
        assert parent[k] == common[k]
    for k in ("placement_sha256", "policy_sha256"):
        assert parent[k] == ref[k]
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    verified_grants(here, members, 2304, joint=True)
    indexed = {m["case"]: m for m in members}
    contexts = protocol["session_contexts"]
    width = protocol["workspace_rows"]
    members = [
        dict(indexed[k], context=n)
        for k, n in zip(protocol["cases"], contexts, strict=True)
    ]
    assert (
        parent["concurrency"] == len(members) == 4
        and sum(len(m["tokens"]) for m in members) == 795
    )
    ids = baseline["rounds"][0]["generated_ids"]
    forced = {m["case"]: ref["control_ids"][m["case"]] for m in members}
    path = out / "c4-retention.json"
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    result = dict(
        phase="loading",
        package_sha256=common["package_sha256"],
        parent_sha256=parent["package_sha256"],
        native_commit=build["native_commit"],
        native_sha256=build["binary_sha256"],
        checkpoint=common["checkpoint"],
        gpu=common["gpu"],
        policy_sha256=expected_layout["policy_sha256"]
        if expected_layout
        else ref["policy_sha256"],
        cache="k8v5",
        concurrency=4,
        rounds=[],
    )
    save(path, result)
    with layout(here, dest, layout_arm, engine, loader, model, "host-budget-long") as (
        physical,
        _,
    ):
        if expected_layout:
            assert (
                read(dest / "runtime/selection.json")["placement_sha256"]
                == expected_layout["placement_sha256"]
            )
            assert sha(dest / "runtime/policy.json") == expected_layout["policy_sha256"]
            assert (
                sha(dest / "runtime/range-ledger.json")
                == expected_layout["range_ledger_sha256"]
            )
            result["placement_sha256"] = expected_layout["placement_sha256"]
        (dest / "runtime/cache-format").write_text("k8v5")
        with load_mixed(
            cfg, loader, model, physical, prices[str(width)], dest, width, contexts
        ) as proc:
            assert sha(Path("/proc") / str(proc.pid) / "exe") == build["binary_sha256"]
            ready = read(dest / "ready.json")["ready"]
            if expected_layout:
                files = expected_layout["host_streams"]
                assert sorted(
                    r["file"] for r in read(dest / "weight-backing.json")["bindings"]
                ) == sorted(files)
                transfers = read(dest / "host-transfer.json")
                result["host_packs"] = {name: transfers[name] for name in files}
                for name, expected in files.items():
                    row = transfers[name]
                    assert (
                        row["retained_sha256"] == expected["retained_sha256"]
                        and row["retained_bytes"] == expected["retained_bytes"]
                    )
                    assert (
                        row["wire_bytes"] == 0
                        and row["transfer_mode"] == "verified_host_pack_delta"
                    )
            for key in (
                "fixed_experts",
                "session_contexts",
                "session_state_bytes",
                "full_kv_format",
                "window_kv_format",
                "shared_expert_upload_bytes",
                "normalization_workspace_bytes",
                "expert_preload_bytes",
            ):
                assert ready[key] == baseline["ready"][key], key
            options = old.Options(proc, 64, "overlap_gather", True, 0)
            clients = {
                key: Admission(
                    options,
                    schedule,
                    segmented_uploads=False,
                    decode_transfer="overlap_gather",
                )
                for key, schedule in [
                    ("four_grants", "visit_retained_wave"),
                    ("decayed", "decayed_visit_retained_wave"),
                ]
            }
            root_token = members[0]["tokens"][0]
            grants = [[[i, 0, len(m["tokens"])] for i, m in enumerate(members)]]
            result["phase"] = "quality"
            save(path, result)
            heads = {}
            for tag, client in clients.items():
                cold_start(sched, proc, root_token)
                heads[tag], _ = quality(
                    client, sched, members, grants, forced, positions=POSITIONS
                )
            delta = differences(heads["four_grants"], heads["decayed"])
            assert len(delta) == len(baseline["heads"]) == 28
            result["logits"] = delta
            result["exact_logits"] = sum(v["fp32_exact"] for v in delta.values())
            result["parent_logits_reproduced"] = all(
                baseline["heads"][k]["sha256"] == v["sha256"]
                for k, v in differences(
                    heads["four_grants"], heads["four_grants"]
                ).items()
            )
            observer = observe_workers(proc.pid, snapshot(proc.pid))
            for i, mode in enumerate(("four_grants", "decayed", *measured_order)):
                cold_start(sched, proc, root_token)
                result["phase"] = "warmup" if i < 2 else "timing"
                save(path, result)
                row = http_burst(
                    here,
                    dest / f"{i}-{mode}",
                    dict(arm=mode, profile_gather=True),
                    sched,
                    clients[mode],
                    step,
                    members,
                    ids,
                    width,
                    64,
                    observe_prompt=observer,
                )
                summary = summarize(row, members, output_tokens=64, prefix_tokens=34)
                assert row["physical_slots"] == summary["peak_clients"] == 4
                if i >= 2:
                    lengths = {
                        row["users"][m["case"]]["slot"]: len(m["tokens"])
                        for m in members
                    }
                    late = [
                        event["counts"]
                        for grant, event in zip(
                            row["decode_grants"], row["decode_steps"], strict=True
                        )
                        if len(grant) == 4
                        and all(pos - lengths[slot] >= 33 for slot, pos in grant)
                    ]
                    retained = sum(c["immediate_retained_h2d_bytes"] for c in late)
                    assert 0 < retained <= summary["late_expert_upload_bytes"]
                    assert all(c["deferred_retained_bytes"] == 0 for c in late)
                    summary["late_immediate_retained_h2d_bytes"] = retained
                    summary["late_other_expert_h2d_bytes"] = (
                        summary["late_expert_upload_bytes"] - retained
                    )
                    result["rounds"].append(
                        dict(
                            arm=mode,
                            **summary,
                            all_expert_upload_bytes=sum(
                                s["counts"]["expert_upload_bytes"]
                                for s in row["decode_steps"]
                            ),
                            workload_sha256=sha(
                                dest / f"{i}-{mode}" / "http-workload.json"
                            ),
                            generated_ids={
                                k: u["ids"] for k, u in row["users"].items()
                            },
                        )
                    )
                    save(path, result)
    rounds = result["rounds"]
    assert (
        len(rounds) == len(measured_order)
        and len({r["workload_sha256"] for r in rounds}) == 1
    )
    pairs = [
        (a, b) if a["arm"] == "four_grants" else (b, a)
        for a, b in zip(rounds[::2], rounds[1::2], strict=True)
    ]
    assert all(a["arm"] == "four_grants" and b["arm"] == "decayed" for a, b in pairs)
    result["paired_late_upload_reduction"] = [
        1 - b["late_expert_upload_bytes"] / a["late_expert_upload_bytes"]
        for a, b in pairs
    ]
    result["paired_immediate_retained_reduction"] = [
        1
        - b["late_immediate_retained_h2d_bytes"]
        / a["late_immediate_retained_h2d_bytes"]
        for a, b in pairs
    ]
    result["paired_decode_speedup"] = [
        b["continuation_aggregate_tok_s"] / a["continuation_aggregate_tok_s"]
        for a, b in pairs
    ]
    result["paired_ttft_p50_speedup"] = [
        a["ttft_p50_s"] / b["ttft_p50_s"] for a, b in pairs
    ]
    result["paired_ttft_p95_speedup"] = [
        a["ttft_p95_s"] / b["ttft_p95_s"] for a, b in pairs
    ]
    result["quality_preserved"] = (
        result["parent_logits_reproduced"]
        and result["exact_logits"] == 28
        and all(r["generated_ids"] == ids for r in rounds)
    )
    result["full_width"] = all(
        r["full_width_continuation_steps"] == 30 and r["late_ranked_layers"] > 0
        for r in rounds
    )
    result["phase"] = "complete"
    save(path, result)
