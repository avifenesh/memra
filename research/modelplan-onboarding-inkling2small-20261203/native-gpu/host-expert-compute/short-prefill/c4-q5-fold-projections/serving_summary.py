"""Summarize real client timings and observed BF16 dispatch as each burst finishes."""

import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def metrics(row):
    return dict(
        ttft_p50_s=row["ttft_p50_s"],
        ttft_p95_s=row["ttft_p95_s"],
        decode_tok_s_user=row["continuation_median_tok_s_user"],
        aggregate_decode_tok_s=row["continuation_aggregate_tok_s"],
        end_to_end_tok_s=row["end_to_end_aggregate_tok_s"],
    )


def summarize(receipt, stock, coverage):
    assert receipt["concurrency"] == stock["concurrency"] == 4
    assert receipt["checkpoint"] == stock["checkpoint"] == coverage["checkpoint"]
    assert receipt["archived_reference_package_sha256"] == stock["package_sha256"]
    fold = receipt["arms"].get("k8v5", {})
    fold_rounds = fold.get("rounds", receipt.get("timed_rounds", []))
    result = dict(
        phase=receipt["phase"],
        checkpoint=receipt["checkpoint"],
        package_sha256=receipt["package_sha256"],
        fold_only=[metrics(row) for row in fold_rounds],
        projection_rounds=[],
    )
    study = receipt.get("projection_trial")
    if not study:
        return result
    result["projection_phase"] = study["phase"]
    result["exact_projection_heads"] = study.get("exact_heads")
    selects = [coverage["selected_calls_per_full_decode"], coverage["grouped_launches_per_full_decode"]]
    for row in study["rounds"]:
        assert row["full_width_continuation_steps"] == 30
        count = row["late_dispatch_counts"]
        prediction = selects if row["arm"] == "selected" else [0, 0]
        result["projection_rounds"].append(
            dict(
                arm=row["arm"],
                **metrics(row),
                observed_counts=count,
                expected_counts=prediction,
                dispatch_matches=count == [prediction],
                matched_greedy_outputs=row["matched_ids"],
            )
        )
    if "pairs" in study:
        result["pairs"] = []
        for pair in study["pairs"]:
            valid = [
                r
                for r in pair["steps"]
                if r["output_token"] <= pair["wholly_matched_prefix_tokens"]
                and r["same_slot_order"]
                and not r["differing_or_missing_counters"]
            ]
            assert len(valid) == pair["matched_native_work"]
            result["pairs"].append(
                dict(
                    aggregate_decode_speedup=pair["aggregate_decode_speedup"],
                    end_to_end_speedup=pair["end_to_end_speedup"],
                    ttft_saved_s=pair["ttft_saved_s"],
                    matching_expert_grants=len(valid),
                    mean_matched_native_ms_saved=mean(r["roundtrip_saved_ms"] for r in valid)
                    if valid
                    else None,
                )
            )
    if study["phase"] == "complete":
        assert len(result["pairs"]) == 2 and len(result["projection_rounds"]) == 4
        result.update(
            measured_quality_preserved=study["measured_quality_preserved"],
            exact_natural_answer_paths=study["identical_answer_paths"],
            natural_answer_score=study["answer_grades"]["correct"],
            faster_decode_both_orders=all(p["aggregate_decode_speedup"] > 1 for p in result["pairs"]),
            full_dispatch_coverage=all(r["dispatch_matches"] for r in result["projection_rounds"]),
        )
    return result


def update():
    source = HERE / "kv-serving.json"
    if not source.is_file():
        return
    read = lambda p: json.loads(p.read_bytes())
    result = summarize(
        read(source), read(HERE.parent / "kv-c4-k8v5/kv-serving.json"), read(HERE / "shape-coverage.json")
    )
    pending = HERE / "serving-summary.pending"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(HERE / "serving-summary.json")


if __name__ == "__main__":
    update()
