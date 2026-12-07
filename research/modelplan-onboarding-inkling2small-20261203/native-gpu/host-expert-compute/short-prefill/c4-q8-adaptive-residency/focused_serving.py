"""Measure the same pinned Q8 engine with different numbers of permanent and reusable experts."""

from pathlib import Path
import time

from cache_control import POSITIONS, load_mixed, natural_grades
from extent_layout import layout
from gather_affinity import observe_workers
from host_budget_serving import http_burst
from late_cpu import LateCPU
from pinned_serving import DecodeTransfer, MODES
from placement_trial import snapshot
from projection_trial import cold_cache
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha
import transfer_trace
from visit_serving import Admission, summarize


def workload(row, folder, members, ids, joint=False):
    result = summarize(row, members, output_tokens=64, prefix_tokens=34)
    assert (
        row["physical_slots"] == result["peak_clients"] == 4
        and result["full_width_continuation_steps"] == 30
    )
    assert len(row["decode_grants"]) == len(row["decode_steps"]) == 63
    generated = {case: user["ids"] for case, user in row["users"].items()}
    assert set(generated) == set(ids) and all(len(v) == 64 for v in generated.values())
    profile = [
        dict(
            positions=batch,
            roundtrip_ms=step["native_roundtrip_ms"],
            counters=step["counts"],
        )
        for batch, step in zip(row["decode_grants"], row["decode_steps"], strict=True)
    ]
    assert all(
        (
            s["counters"]["small_bf16_projections"],
            s["counters"]["grouped_bf16_launches"],
        )
        == (401 if joint else 384, 48)
        for s in profile[-30:]
    )
    if joint:
        assert all(s["counters"]["joint_q8_layers"] == 48 for s in profile[-30:])
        assert (
            sum(s["counters"].get("pinned_retained_bytes", 0) for s in profile[-30:])
            > 0
        )
    assert (
        sum(s["counters"]["expert_upload_bytes"] for s in profile[-30:])
        == result["late_expert_upload_bytes"]
    )
    result.update(
        generated_ids=generated,
        exact_paths=generated == ids,
        http_result_sha256=sha(folder / "http-result.json"),
        workload_sha256=sha(folder / "http-workload.json"),
        decode_profile=profile,
        prompt_counters=[g["native_counters"] for g in row["grants"]],
    )
    return result


def quality_gate(heads, grades, rounds, control):
    expected = control["heads"]
    assert len(heads) == len(expected) == 28 and set(heads) == set(expected)
    exact = [k for k, v in heads.items() if v["sha256"] == expected[k]["sha256"]]
    uncertain = [k for k, v in expected.items() if v["control_top_probability"] <= 0.9]
    natural = grades["cases"] == control["natural_cases"]
    http = all(r["exact_paths"] for r in rounds)
    return dict(
        exact_heads=len(exact),
        uncertain_heads=len(uncertain),
        exact_uncertain_heads=len(set(exact).intersection(uncertain)),
        matched_natural_paths=natural,
        matched_64_token_paths=http,
        preserved=len(exact) == 28 and natural and http,
    )


def view(here, dest, candidate):
    if not candidate:
        return here
    work = dest / "loader-inputs"
    work.mkdir()
    selected = {
        "expert-policy.json": "candidate-policy.json",
        "staged-placement.json": "candidate-placement.json",
        "extent-stages.json": "candidate-stages.json",
    }
    if (here / "candidate-overlay.json").is_file():
        selected.update(
            {
                "trained-weights.json": "candidate-selection.json",
                "overlay-qualified.json": "candidate-overlay.json",
            }
        )
    for name in (
        "staged-placement.json",
        "extent-stages.json",
        "overlay-qualified.json",
        "expert-policy.json",
        "visit-retention.native",
        "extent-launcher",
        "host-budget-launcher",
        "trained-weights.json",
        "expert-ranges.npz",
    ):
        (work / name).symlink_to((here / selected.get(name, name)).resolve(strict=True))
    return work


def joint_policy(here, common, build):
    if not (here / "placement-control.json").is_file():
        return None
    from select_control import select_control

    selected = read(here / "placement-control.json")
    verified = read(here / "joint-verified.json")
    prior = read(here / "joint-parent.json")
    assert selected == select_control(verified)
    assert verified["report_sha256"] == sha(here / "joint-parent.json")
    assert prior["phase"] == "complete" and prior["build"] == build
    assert prior["gpu"] == common["gpu"] and prior["checkpoint"] == common["checkpoint"]
    assert prior["quality"][selected["arm"]]["measured_quality_preserved"]
    return selected


def client_for(here, options, baseline, selected):
    if selected is not None:
        from joint_admission import clients_for

        rules = read(here / "eight-projections.json")["rules"]
        return clients_for(options, rules)[selected["arm"]]
    return Admission(
        DecodeTransfer(options, MODES["pinned"]),
        "visit_retained_wave",
        segmented_uploads=False,
        projection_rules=baseline["projection_rules"],
    )


def run(
    here, out, common, engine, cfg, loader, model, prices, sched, step, old, members,
    *, policy_for=joint_policy,
):
    baseline = read(here / "pinned-result.json")
    parent = read(here / "parent-result.json")
    protocol = read(here / "armed.json")
    proof = read(here / "candidate-stage-check.json")
    build = read(here / "cache-build.json")
    selected = policy_for(here, common, build)
    assert baseline["phase"] == "complete" and baseline["measured_quality_preserved"]
    assert selected is not None or baseline["build"] == build
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    assert (
        baseline["checkpoint"] == proof["checkpoint"] == common["checkpoint"]
        and baseline["gpu"] == common["gpu"]
    )
    assert (
        sha(here / "candidate-policy.json") == proof["native_policy_sha256"]
        and sha(here / "candidate-placement.json")
        == proof["candidate_placement_sha256"]
    )
    assert (
        sha(here / "candidate-stages.json") == proof["candidate_stages_sha256"]
        and sha(here / "staged-placement.json") == proof["source_placement_sha256"]
    )
    if selected:
        overlay = read(here / "candidate-overlay.json")
        assert (
            overlay["policy_sha256"]
            == proof["selection_sha256"]
            == sha(here / "candidate-selection.json")
        )
        assert (
            overlay["native_checker_sha256"] == proof["expected_native_checker_sha256"]
        )
        assert overlay["payload_bytes"] == proof["expected_overlay_payload_bytes"]
        assert overlay["native_bound_experts"] == proof["file_overlay_experts"]
    verified_grants(here, members, 2304, joint=True)
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    by_case = {m["case"]: m for m in members}
    members = [
        dict(by_case[k], context=c)
        for k, c in zip(protocol["cases"], contexts, strict=True)
    ]
    assert (
        contexts == [262144, 820, 820, 820]
        and sum(len(m["tokens"]) for m in members) == 795
    )
    control = parent["arms"]["q8"]
    ids = control["rounds"][0]["generated_ids"]
    reference = read(here / "serving-reference.json")
    forced = {k: reference["control_ids"][k] for k in ids}
    grants = [[[i, 0, len(m["tokens"])] for i, m in enumerate(members)]]
    expected = dict(
        heads=control["heads"],
        natural_cases=baseline["trial"]["answer_grades"]["cases"],
    )
    result_path = out / "c4-residency.json"
    order = ("control", "expanded", "control")
    result = dict(
        package_sha256=common["package_sha256"],
        checkpoint=baseline["checkpoint"],
        gpu=baseline["gpu"],
        build=build,
        cache="q8",
        loads=[],
    )
    if selected is not None:
        result["serving_control"] = selected
    if result_path.exists():
        prior = read(result_path)
        assert prior["package_sha256"] == result["package_sha256"]
        result["loads"] = prior["loads"]
        assert [r["arm"] for r in result["loads"]] == list(
            order[: len(result["loads"])]
        )
    for index, arm in enumerate(order):
        if index < len(result["loads"]):
            continue
        candidate = arm == "expanded"
        dest = out / f"model-{time.time_ns()}"
        dest.mkdir()
        path = dest / "measurement.json"
        result.update(phase="loading", active_load=index, directory=dest.name)
        save(result_path, result)
        item = dict(arm=arm, order=index, directory=dest.name, rounds=[])
        inputs = view(here, dest, candidate)
        with layout(inputs, dest, engine, loader, model) as physical:
            (dest / "runtime/cache-format").write_text("q8")
            probe, env = transfer_trace.prepare(here, dest)
            assert probe["verified"]
            with transfer_trace.loaded(
                load_mixed(
                    cfg,
                    loader,
                    model,
                    physical,
                    prices[str(width)],
                    dest,
                    width,
                    contexts,
                ),
                env,
            ) as proc:
                assert (
                    sha(Path("/proc") / str(proc.pid) / "exe") == build["binary_sha256"]
                )
                overlay = read(dest / "overlay-build.json")
                qualified = read(inputs / "overlay-qualified.json")
                assert all(
                    overlay[k] == qualified[k]
                    for k in (
                        "count",
                        "planes",
                        "payload_bytes",
                        "backing_file_bytes",
                        "shard_sha256",
                    )
                )
                ready = read(dest / "ready.json")["ready"]
                assert ready["decode_cache_bytes"] == physical["base_decode_slot_bytes"]
                assert ready["fixed_experts"] == sum(
                    map(len, read(inputs / "expert-policy.json")["device_resident_ids"])
                )
                assert (
                    ready["session_contexts"] == contexts
                    and ready["session_state_bytes"]
                    == control["ready"]["session_state_bytes"]
                )
                assert (
                    ready["full_kv_format"]
                    == ready["window_kv_format"]
                    == "q8_group32_f16_scale"
                )
                item.update(
                    ready=ready,
                    overlay=overlay,
                    placement_sha256=sha(inputs / "staged-placement.json"),
                    policy_sha256=sha(inputs / "expert-policy.json"),
                )
                options = old.Options(proc, 64, "overlap_gather", True, 0)
                client = client_for(here, options, baseline, selected)
                token = members[0]["tokens"][0]
                cold_cache(sched, proc, token)
                heads = quality(
                    client, sched, members, grants, forced, positions=POSITIONS
                )[0]
                item["heads"] = differences(heads, heads)
                workers = snapshot(proc.pid)
                for attempt in range(3):
                    result["phase"] = "warming" if attempt == 0 else "timing"
                    save(result_path, result)
                    cold_cache(sched, proc, token)
                    late = LateCPU(proc.pid, workers, users=4, prefix=34, output=64)
                    folder = dest / f"http-{attempt}"
                    row = http_burst(
                        here,
                        folder,
                        dict(arm="pinned", profile_gather=True),
                        late.scheduler(sched),
                        client,
                        step,
                        members,
                        ids,
                        width,
                        64,
                        observe_prompt=observe_workers(proc.pid, workers),
                    )
                    sample = workload(
                        row, folder, members, ids, joint=selected is not None
                    )
                    sample["arm"] = arm
                    sample["late_cpu"] = late.result(30)
                    if attempt:
                        item["rounds"].append(sample)
                        save(path, item)
                cold_cache(sched, proc, token)
                folder = dest / "grades"
                folder.mkdir()
                result["phase"] = "quality"
                save(result_path, result)
                item["grades"] = natural_grades(
                    here, folder, model, protocol, client, sched, members, contexts
                )
                item["quality"] = quality_gate(
                    item["heads"], item["grades"], item["rounds"], expected
                )
                save(path, item)
                windows = []
                if item["quality"]["matched_64_token_paths"]:
                    result["phase"] = "profiling"
                    save(result_path, result)
                    windows = transfer_trace.capture(
                        proc,
                        dest,
                        sched,
                        {arm: client},
                        members,
                        ids,
                        item["rounds"][0]["decode_profile"],
                        arms=(arm,),
                        **({"positions": (34, 36)} if selected else {}),
                    )
            if windows:
                item["activity"] = transfer_trace.activity_report(dest, windows)
        save(path, item)
        result["loads"].append(item)
        save(result_path, result)
    assert (
        len({r["workload_sha256"] for l in result["loads"] for r in l["rounds"]}) == 1
    )
    result["quality_preserved"] = all(
        l["quality"]["preserved"] for l in result["loads"]
    )
    result["comparisons"] = []
    for control_load in (result["loads"][0], result["loads"][2]):
        for a, b in zip(
            control_load["rounds"], result["loads"][1]["rounds"], strict=True
        ):
            result["comparisons"].append(
                dict(
                    control_order=control_load["order"],
                    aggregate_speedup=b["continuation_aggregate_tok_s"]
                    / a["continuation_aggregate_tok_s"],
                    ttft_change_s=b["ttft_p50_s"] - a["ttft_p50_s"],
                    late_H2D_saved_bytes=a["late_expert_upload_bytes"]
                    - b["late_expert_upload_bytes"],
                    end_to_end_speedup=b["end_to_end_aggregate_tok_s"]
                    / a["end_to_end_aggregate_tok_s"],
                )
            )
    save(result_path, dict(result, phase="complete"))
