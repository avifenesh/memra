"""Measure the Q8-key/Q5-value cache with part of its KV saving reserved for experts."""

import os
from pathlib import Path
import time

from cache_control import POSITIONS, load_mixed
from gather_affinity import observe_workers
from host_budget_serving import layout, http_burst
from placement_trial import snapshot
from quality_helpers import quality, differences
from serving_helpers import read, save, sha
from visit_serving import Admission, summarize


def install_policy(runtime, here, spec, rules, budget):
    original = runtime / "policy.json"
    candidate = here / "restored-policy.json"
    replacement = read(candidate)
    assert sha(original) == budget["policy_sha256"] and sha(candidate) == budget["candidate_policy_sha256"]
    assert rules["device_resident_ids"] == spec["device_resident_ids"] == replacement["device_resident_ids"]
    assert (
        set(rules)
        == set(replacement)
        == {"device_resident_ids", "decode_cache_slots", "borrowed_decode_cache_slots"}
    )
    assert spec["base_decode_slot_counts"] == rules["decode_cache_slots"]
    assert sum(replacement["decode_cache_slots"]) == budget["proposed_base_slots"]
    assert 0 < budget["native_expert_budget_bytes"] - spec["budget"] <= budget["global_kv_savings_bytes"]
    link = runtime / "restored-policy.pending"
    link.symlink_to(candidate.resolve())
    os.replace(link, original)
    return dict(
        spec,
        budget=budget["native_expert_budget_bytes"],
        base_decode_slot_counts=replacement["decode_cache_slots"],
        base_decode_slot_bytes=spec["base_decode_slot_bytes"] + budget["added_base_payload_bytes"],
    )


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    plan = read(here / "armed.json")
    parent = read(here / "parent-result.json")
    budget = read(here / "restored-budget.json")
    reference = read(here / "serving-reference.json")
    assert parent["phase"] == "complete" and parent["concurrency"] == 4 and parent["gpu"] == common["gpu"]
    assert (
        sha(here / "armed.json") == parent["protocol_sha256"] and budget["checkpoint"] == parent["checkpoint"]
    )
    assert (
        parent["policy_sha256"] == budget["policy_sha256"]
        and sha(here / "visit-retention.native") == parent["build"]["binary_sha256"]
    )
    original = parent["arms"]["k8v5"]
    by_name = {m["case"]: m for m in members}
    contexts = plan["session_contexts"]
    members = [dict(by_name[n], context=c) for n, c in zip(plan["cases"], contexts, strict=True)]
    width = plan["workspace_rows"]
    assert len(members) == 4 and sum(len(m["tokens"]) for m in members) == 795
    forced = {m["case"]: reference["control_ids"][m["case"]] for m in members}
    generated = original["rounds"][0]["generated_ids"]
    spans = [[[s, 0, len(m["tokens"])] for s, m in enumerate(members)]]
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    receipt = out / "c4-restored.json"
    data = dict(
        package_sha256=common["package_sha256"],
        checkpoint=parent["checkpoint"],
        gpu=parent["gpu"],
        candidate_policy_sha256=budget["candidate_policy_sha256"],
        parent_result_sha256=sha(here / "parent-result.json"),
        concurrency=4,
        phase="loading",
        rounds=[],
    )
    save(receipt, data)
    with layout(here, dest, "control", engine, loader, model, "host-budget-long") as (spec, rules):
        physical = install_policy(dest / "runtime", here, spec, rules, budget)
        (dest / "runtime/cache-format").write_text("k8v5")
        with load_mixed(cfg, loader, model, physical, prices[str(width)], dest, width, contexts) as proc:
            assert sha(Path("/proc") / str(proc.pid) / "exe") == parent["build"]["binary_sha256"]
            ready = read(dest / "ready.json")["ready"]
            for field in (
                "full_kv_format",
                "window_kv_format",
                "session_contexts",
                "full_kv_bytes",
                "window_kv_bytes",
                "fixed_experts",
                "expert_preload_bytes",
                "shared_expert_upload_bytes",
            ):
                assert ready[field] == original["ready"][field], field
            assert (
                ready["decode_cache_bytes"]
                == original["ready"]["decode_cache_bytes"] + budget["added_base_payload_bytes"]
            )
            client = Admission(
                old.Options(proc, 64, "overlap_gather", True, 0),
                "visit_retained_wave",
                segmented_uploads=False,
            )
            data.update(phase="quality", base_cache_bytes=ready["decode_cache_bytes"])
            save(receipt, data)
            heads, _ = quality(client, sched, members, spans, forced, positions=POSITIONS)
            hashes = {k: v["sha256"] for k, v in differences(heads, heads).items()}
            assert hashes.keys() == original["heads"].keys() and len(hashes) == 28
            data["exact_heads"] = sum(h == original["heads"][k]["sha256"] for k, h in hashes.items())
            data["heads"] = hashes
            observe = observe_workers(proc.pid, snapshot(proc.pid))
            for label in ("warm", "timed-0", "timed-1"):
                for slot in range(4):
                    sched.reset(client, slot)
                data["phase"] = label
                save(receipt, data)
                directory = dest / label
                row = http_burst(
                    here,
                    directory,
                    dict(arm="restored", profile_gather=True),
                    sched,
                    client,
                    step,
                    members,
                    generated,
                    width,
                    64,
                    observe_prompt=observe if label != "warm" else None,
                )
                state = sched.event(client, memory_state=True)
                assert (
                    state["event"] == "memory_state"
                    and state["decode_cache_bytes"]
                    == ready["decode_cache_bytes"] + state["borrowed_decode_bytes"]
                )
                if label != "warm":
                    measured = summarize(row, members, output_tokens=64, prefix_tokens=34)
                    assert measured["peak_clients"] == 4 and measured["full_width_continuation_steps"] == 30
                    data["rounds"].append(
                        dict(
                            measured,
                            memory=state,
                            http_sha256=sha(directory / "http-result.json"),
                            prompt=[g["native_counters"] for g in row["grants"]],
                        )
                    )
    predicted = budget["fresh_monotonic_context"]["restored_k8v5"]["820"]["borrowed_bytes"]
    data.update(
        phase="complete",
        verified_top_tier=all(r["memory"]["borrowed_decode_bytes"] == predicted for r in data["rounds"]),
        quality_preserved=data["exact_heads"] == 28 and all(r["matched_ids"] for r in data["rounds"]),
    )
    save(receipt, data)
