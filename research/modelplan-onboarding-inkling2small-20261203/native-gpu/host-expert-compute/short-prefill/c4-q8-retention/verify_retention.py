"""Reconstruct the retention crossover from the original Layby arrivals and native events."""

import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-residual-projections"))
from verify_serving import sha, verify_burst


def read(path):
    return json.loads(path.read_bytes())


def verify(root):
    job = read(HERE / "job.json")
    prior = read(HERE / "first-package/files.json")
    control_path = SHORT / "kv-c4-k8v5/kv-serving.json"
    assert sha(control_path) == prior["parent-result.json"]
    control = read(control_path)
    baseline = control["arms"]["q8"]
    report_path = root / "c4-retention.json"
    report = read(report_path)
    assert report["phase"] == "complete" and report["quality_preserved"] and report["full_width"]
    assert report["checkpoint"] == control["checkpoint"] and report["gpu"] == control["gpu"]
    assert report["package_sha256"] == job["package_sha256"] and report["parent_sha256"] == control["package_sha256"]
    assert report["native_sha256"] == prior["visit-retention.native"]
    assert report["projection_reference_sha256"] == prior["q8-projection-result.json"]
    assert report["projection_arm"] == "six_shapes" and len(report["projection_rules"]) == 6
    heads = baseline["heads"]
    assert heads.keys() == report["logits"].keys() and len(heads) == 28
    for name, expected in heads.items():
        observed = report["logits"][name]
        assert observed["sha256"] == expected["sha256"] and observed["fp32_exact"] and observed["max_abs"] == 0
    uncertain = sum(v["control_top_probability"] <= 0.9 for v in heads.values())
    assert uncertain == baseline["non_saturated_heads"] and report["parent_logits_reproduced"]
    assert list(report["natural_answers"]) == ["four_grants", "decayed"]
    grades = baseline["answer_grades"]
    for row in report["natural_answers"].values():
        assert row["exact"] and row["grades"] == grades
    ids = baseline["rounds"][0]["generated_ids"]
    model, = root.glob("model-*")
    ready = read(model / "ready.json")["ready"]
    assert ready["session_contexts"] == [262144, 820, 820, 820] == baseline["ready"]["session_contexts"]
    assert ready["full_kv_format"] == ready["window_kv_format"] == "q8_group32_f16_scale"
    rounds = report["rounds"]
    assert [r["arm"] for r in rounds] == ["four_grants", "decayed", "decayed", "four_grants"]
    verified = []
    for i, row in enumerate(rounds, start=2):
        folder = model / f"{i}-{row['arm']}"
        burst = verify_burst(model, folder, row, ids)
        raw = read(folder / "http-result.json")
        work = read(folder / "http-workload.json")
        prompt_lengths = {raw["users"][s["id"]]["slot"]: len(s["turns"][0]["input_ids"]) for s in work["sessions"]}
        assert sum(prompt_lengths.values()) == 795
        assert sha(folder / "server-turns.json") == raw["server_turns_sha256"]
        steps = [(g, s) for g, s in zip(raw["decode_grants"], raw["decode_steps"], strict=True)
                 if len(g) == 4 and all(pos - prompt_lengths[slot] >= 33 for slot, pos in g)]
        assert len(steps) == len(row["late_steps"]) == 30
        for (grant, event), published in zip(steps, row["late_steps"], strict=True):
            assert published == dict(positions=grant, native_ms=event["native_roundtrip_ms"], counts=event["counts"])
        counters = [s["counts"] for _, s in steps]
        def total(key):
            return sum(c[key] for c in counters)
        all_bytes = total("expert_upload_bytes")
        retained = total("immediate_retained_h2d_bytes")
        assert all_bytes == row["late_expert_upload_bytes"] and retained == row["late_immediate_retained_h2d_bytes"]
        assert total("deferred_retained_bytes") == 0
        assert all((c["small_bf16_projections"], c["grouped_bf16_launches"]) == (384, 48) for c in counters)
        assert row["late_cpu"]["complete"] and row["late_cpu"]["full_width_grants"] == 30
        burst.update(full_request_aggregate_tok_s=raw["aggregate_tok_s"], total_GB_per_step=all_bytes / 30e9,
                     retained_GB_per_step=retained / 30e9, other_GB_per_step=(all_bytes-retained) / 30e9,
                     upload_calls_per_step=total("expert_upload_calls") / 30,
                     gather_prepare_ms_per_step=total("gathered_prepare_ns") / 30e6,
                     gather_wait_ms_per_step=total("gathered_wait_ns") / 30e6,
                     process_cores=row["late_cpu"]["process_cores"],
                     worker_cores=row["late_cpu"]["gather_worker_cores"])
        verified.append(burst)
    assert all(row["matched_tokens"] for row in verified)
    gains = [b["continuation_aggregate_tok_s"] / a["continuation_aggregate_tok_s"]
             for a, b in ((verified[0], verified[1]), (verified[3], verified[2]))]
    assert all(isclose(a, b) for a, b in zip(gains, report["paired_decode_speedup"], strict=True))
    arms = {arm: {k: mean(r[k] for r in verified if r["arm"] == arm)
                  for k in ("total_GB_per_step", "retained_GB_per_step", "other_GB_per_step", "upload_calls_per_step",
                            "gather_prepare_ms_per_step", "gather_wait_ms_per_step", "process_cores", "worker_cores")}
            for arm in ("four_grants", "decayed")}
    return dict(report_sha256=sha(report_path), package_sha256=job["package_sha256"], reference_sha256=sha(control_path),
                session_contexts=ready["session_contexts"], exact_heads=len(heads), exact_uncertain_heads=uncertain,
                natural_answers=grades["correct"], archived_hosted_answers=grades["hosted_correct"],
                output_cap_cases=grades["capped"], raw_http=verified, paired_decode_speedup=gains, arm_means=arms)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
