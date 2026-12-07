"""Summarize the completed four-user KV experiment against the hosted answer receipts."""

import hashlib
import json
from pathlib import Path
import sys

from grant_profiles import report as repeated_grants
from live_timings import quality_summary


def answer_rows(arm, cases, reference):
    grades = arm["answer_grades"]
    rows = {}
    for case in cases:
        hosted = reference["rows"][case]["openrouter"]
        native = grades["cases"][case]
        assert native["hosted_row_sha256"] == hosted["row_sha256"]
        assert native["hosted_answer"] == hosted["answer"] and native["hosted_correct"] == hosted["correct"]
        assert native["target"] == reference["rows"][case]["target"]
        rows[case] = dict(
            answer=native["answer"],
            correct=native["correct"],
            stop=native["stop"],
            tokens=len(native["generated_ids"]),
            target=native["target"],
            hosted_answer=hosted["answer"],
            hosted_correct=hosted["correct"],
            hosted_row_sha256=hosted["row_sha256"],
        )
    assert grades["correct"] == sum(r["correct"] for r in rows.values())
    return rows


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def compare(source, http, reference):
    assert source["phase"] == http["phase"] == "complete"
    assert source["concurrency"] == 4 and source["session_contexts"] == [262144, 820, 820, 820]
    assert reference["reference_model"] == "thinkingmachines/inkling-2-small"
    repeat = repeated_grants(source, http)
    cases = source["cases"]
    arms = {}
    for name, fmt in (("q8", "q8_group32_f16_scale"), ("k8v5", "k8_v5_group32_f16_scale")):
        official = source["arms"][name]
        ready = official["ready"]
        assert ready["full_kv_format"] == ready["window_kv_format"] == fmt
        assert ready["fixed_experts"] == 6614 and ready["session_contexts"] == source["session_contexts"]
        quality = quality_summary(official["heads"])
        assert quality == http["teacher_forced_against_q8"][name]
        grades = answer_rows(official, cases, reference)
        arms[name] = dict(
            kv_format=fmt,
            cap_global_kv_bytes=ready["full_kv_bytes"],
            cap_window_kv_bytes=ready["window_kv_bytes"],
            rounds=http["rounds"][name],
            teacher_forced_against_q8=quality,
            cases=grades,
            memra_correct=sum(r["correct"] for r in grades.values()),
            openrouter_correct=sum(r["hosted_correct"] for r in grades.values()),
            repeated_grant_work_matches=repeat["arms"][name]["matched_native_work"],
        )
    assert len({r["workload_sha256"] for a in arms.values() for r in a["rounds"]}) == 1
    forced = source["arms"]["k8v5"]["heads"]
    uncertain = {name: v for name, v in forced.items() if v["control_top_probability"] <= 0.90}
    path = {}
    for case in cases:
        a, b = [source["arms"][name]["rounds"][0]["generated_ids"][case] for name in ("q8", "k8v5")]
        path[case] = dict(common_prefix_tokens=common_prefix(a, b), total_tokens=len(a))
    return dict(
        checkpoint=source["checkpoint"],
        package_sha256=source["package_sha256"],
        binary_sha256=source["build"]["binary_sha256"],
        gpu=source["gpu"],
        cases=cases,
        reference_model=reference["reference_model"],
        reference_provider=reference["reference_provider"],
        concurrency=4,
        session_contexts=source["session_contexts"],
        prompt_tokens=source["prompt_tokens"],
        answer_budget=source["arms"]["k8v5"]["answer_grades"]["max_new_tokens"],
        arms=arms,
        across_cache_greedy_prefix=path,
        non_saturated_positions=uncertain,
        scope="Two timed bursts per cache with four short prompts. Late rates use 30 steps with four users. "
        "Teacher-forced KL uses the local Q8/Q8 full-vocabulary logits. Hosted reference grades use natural answers.",
    )


if __name__ == "__main__":
    source, http, reference, output = map(Path, sys.argv[1:])
    result = compare(*(json.loads(p.read_bytes()) for p in (source, http, reference)))
    result["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, http, reference)
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
