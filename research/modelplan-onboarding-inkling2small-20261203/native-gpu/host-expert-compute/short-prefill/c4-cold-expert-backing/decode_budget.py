"""Measure the four-user decode budget against six times Memra's starting throughput."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kv-c4-k8v5"
sys.path.insert(0, str(BASE))
from grant_profiles import late_steps


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calculate():
    parent_path = BASE / "kv-serving.json"
    cold_path = HERE / "c4-cold-experts.json"
    comparison = read(HERE / "comparison.json")
    cold, original = read(cold_path), read(parent_path)
    assert cold["phase"] == original["phase"] == "complete" and cold["quality_preserved"]
    assert comparison["cold_report_sha256"] == sha(cold_path)
    assert comparison["parent_report_sha256"] == cold["parent_report_sha256"] == sha(parent_path)
    assert cold["concurrency"] == original["concurrency"] == 4
    assert cold["gpu"] == original["gpu"] and cold["checkpoint"] == original["checkpoint"]
    assert cold["cache"] == "k8v5"
    stock = original["arms"]["k8v5"]["rounds"]
    target = 6 * mean(row["continuation_aggregate_tok_s"] for row in stock)
    budget_ms = 4000 / target
    archive = HERE.parent / "wide-decode/serving"
    trace = read(archive / "partial-decode.json")
    assert trace["users"] == 8 and trace["samples"] == 1
    trace_file = archive / "partial-decode/activity.tsv.gz"
    with gzip.open(trace_file, "rb") as stream:
        assert trace["activity_sha256"] == hashlib.file_digest(stream, "sha256").hexdigest()
    # This reference uses time spent in HtoD, including neither kernels nor idle time.
    historical_gb_s = trace["h2d_bytes"] / trace["h2d_ms"] / 1e6
    rounds = []
    for index, (served, paired) in enumerate(zip(cold["rounds"], comparison["rounds"], strict=True)):
        input_path = HERE / f"timed-{index}/http-result.json"
        assert paired["http_sha256"] == sha(input_path)
        http = read(input_path)
        assert http["client_peak_inflight"] == 4 and served["matched_ids"]
        profile = [
            dict(positions=p, roundtrip_ms=d["native_roundtrip_ms"], counters=d["counts"])
            for p, d in zip(http["decode_grants"], http["decode_steps"], strict=True)
        ]
        late = list(late_steps(dict(served, decode_profile=profile)).values())
        counts = [s["counters"] for s in late]
        assert sum(c["expert_upload_bytes"] for c in counts) == served["late_expert_upload_bytes"]
        assert (
            sum(c["gathered_prepare_ns"] for c in counts)
            == served["continuation_native_gather"]["gathered_prepare_ns"]["sum"]
        )
        assert all(c["expert_upload_bytes"] >= c["gathered_upload_bytes"] for c in counts)
        wall = mean(s["roundtrip_ms"] for s in late)
        prep = mean(c["gathered_prepare_ns"] for c in counts) / 1e6
        payload = mean(c["expert_upload_bytes"] for c in counts)
        staged = mean(c["gathered_upload_bytes"] for c in counts)
        max_bytes = historical_gb_s * 1e6 * budget_ms
        rounds.append(
            dict(
                http_result_sha256=sha(input_path),
                late_width_four_grants=len(late),
                measured_native_mean_ms=wall,
                measured_gather_prepare_mean_ms=prep,
                gather_prepare_fraction_of_wall=prep / wall,
                idealized_speedup_from_removing_only_gather_preparation=wall / (wall - prep),
                measured_upload_GB_per_step=payload / 1e9,
                measured_gathered_GB_per_step=staged / 1e9,
                measured_other_upload_GB_per_step=(payload - staged) / 1e9,
                mean_expert_cache_misses=mean(c["expert_cache_misses"] for c in counts),
                mean_upload_calls=mean(c["expert_upload_calls"] for c in counts),
                link_GB_s_required_at_sixfold_with_current_bytes=payload / budget_ms / 1e6,
                transfer_ms_at_historical_rate=payload / historical_gb_s / 1e6,
                minimum_bytes_reduction_fraction_at_historical_rate=max(0, 1 - max_bytes / payload),
            )
        )
    return dict(
        checkpoint=cold["checkpoint"],
        gpu=cold["gpu"],
        concurrency=4,
        model_format="Mel EXL3 3.17 bpw",
        kv="Q8 keys, Q5 values",
        rounds=rounds,
        stock_decode_tok_s=[r["continuation_aggregate_tok_s"] for r in stock],
        sixfold_target_aggregate_tok_s=target,
        sixfold_four_token_budget_ms=budget_ms,
        historical_single_stream_h2d_GB_s=historical_gb_s,
        historical_activity_sha256=trace["activity_sha256"],
        limitations="The target is six times the mean of Memra's two original four-user Q8/Q5 bursts. "
        "The bandwidth scenario uses one measured eight-user Q8/Q8 grant with a single copy stream. "
        "The actual cold four-user link bandwidth and its overlap with compute require the new CUPTI trace. "
        "The CPU scenario assumes every nanosecond of gather preparation sits on the critical path and could be eliminated.",
    )


if __name__ == "__main__":
    (HERE / "decode-budget.json").write_text(json.dumps(calculate(), indent=2) + "\n")
