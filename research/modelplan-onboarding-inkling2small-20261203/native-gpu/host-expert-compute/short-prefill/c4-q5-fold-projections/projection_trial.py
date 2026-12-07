"""Measure the selected BF16 projections and default dispatch on one Q8/Q5 model load."""

from grant_profiles import WORK, late_steps, paired
from host_budget_serving import http_burst
from quality_helpers import differences
from serving_helpers import sha
from visit_serving import summarize


EXPERT_WORK = tuple(k for k in WORK if k != "kernel_launches")


def cold_cache(sched, proc, token):
    result = sched.event(
        proc,
        session=0,
        tokens=[token],
        max_tokens=0,
        stream=False,
        cold_decode_cache=True,
        decode_cache=False,
    )
    assert result["event"] == "done" and result["prompt_tokens"] == 1 and result["tokens"] == []
    sched.reset(proc, 0)


def measure_projections(
    here,
    dest,
    proc,
    sched,
    step,
    members,
    ids,
    width,
    clients,
    original_heads,
    original_grades,
    observer,
    candidate_heads,
    candidate_grades,
    publish,
    *,
    arms=("default", "selected"),
    expected_dispatch=None,
    late_observer=None,
):
    result = dict(phase="quality", plan_sha256=sha(here / "projection-plan.json"), rounds=[])
    publish(result)
    token = members[0]["tokens"][0]
    cold_cache(sched, proc, token)
    deltas = differences(original_heads, candidate_heads())
    assert len(deltas) == 28
    result["heads"] = deltas
    result["exact_heads"] = sum(v["fp32_exact"] for v in deltas.values())
    result["argmax_matches"] = sum(v["argmax_equal"] for v in deltas.values())
    a, b = arms
    for index, arm in enumerate((a, b, a, b, b, a)):
        cold_cache(sched, proc, token)
        result.update(phase="warming" if index < 2 else "timing", arm=arm)
        publish(result)
        directory = dest / f"projection-{index}-{arm}"
        late = late_observer() if index >= 2 and late_observer is not None else None
        row = http_burst(
            here,
            directory,
            dict(arm=arm, profile_gather=True),
            late.scheduler(sched) if late is not None else sched,
            clients[arm],
            step,
            members,
            ids,
            width,
            64,
            observe_prompt=observer if index >= 2 else None,
        )
        if index < 2:
            continue
        sample = summarize(row, members, output_tokens=64, prefix_tokens=34)
        assert (
            row["physical_slots"] == sample["peak_clients"] == 4
            and sample["full_width_continuation_steps"] == 30
        )
        sample.update(
            arm=arm,
            generated_ids={case: user["ids"] for case, user in row["users"].items()},
            http_result_sha256=sha(directory / "http-result.json"),
            workload_sha256=sha(directory / "http-workload.json"),
            decode_profile=[
                dict(positions=batch, roundtrip_ms=d["native_roundtrip_ms"], counters=d["counts"])
                for batch, d in zip(row["decode_grants"], row["decode_steps"], strict=True)
            ],
        )
        dispatch = [
            (d["counters"].get("small_bf16_projections", 0), d["counters"].get("grouped_bf16_launches", 0))
            for d in late_steps(sample).values()
        ]
        sample["late_dispatch_counts"] = sorted(set(dispatch))
        if expected_dispatch is not None:
            assert set(dispatch) == {expected_dispatch[arm]}, (arm, set(dispatch), expected_dispatch[arm])
        elif arm == b:
            assert all(projections > 144 and groups > 0 for projections, groups in dispatch), dispatch
        else:
            assert set(dispatch) == {(0, 0)}, dispatch
        if late is not None:
            sample["late_cpu"] = late.result(30)
            sample["prompt_profile"] = [
                dict(counters=g["native_counters"], cpu=g["native_process_profile"]) for g in row["grants"]
            ]
        result["rounds"].append(sample)
        publish(result)
    result["pairs"] = []
    for first, second in ((0, 1), (3, 2)):
        control, changed = result["rounds"][first], result["rounds"][second]
        assert control["workload_sha256"] == changed["workload_sha256"]
        comparison = paired(control, changed, EXPERT_WORK)
        comparison.update(
            ttft_saved_s=control["ttft_p50_s"] - changed["ttft_p50_s"],
            aggregate_decode_speedup=changed["continuation_aggregate_tok_s"]
            / control["continuation_aggregate_tok_s"],
            end_to_end_speedup=changed["end_to_end_aggregate_tok_s"] / control["end_to_end_aggregate_tok_s"],
        )
        result["pairs"].append(comparison)
    result["phase"] = "grading"
    publish(result)
    cold_cache(sched, proc, token)
    result["answer_grades"] = candidate_grades()
    result["identical_answer_paths"] = result["answer_grades"]["cases"] == original_grades["cases"]
    result.update(
        phase="complete",
        measured_quality_preserved=(
            result["exact_heads"] == 28
            and result["identical_answer_paths"]
            and all(r["matched_ids"] for r in result["rounds"])
        ),
    )
    publish(result)
