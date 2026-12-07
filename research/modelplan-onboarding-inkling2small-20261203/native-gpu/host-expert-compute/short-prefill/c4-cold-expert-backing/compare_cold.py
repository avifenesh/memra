"""Compare cold-expert host backing with the original four-client Q8/Q5 run."""

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kv-c4-k8v5"
sys.path.insert(0, str(BASE))
from grant_profiles import paired


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report():
    entry = HERE / "c4-cold-experts.json"
    source = BASE / "kv-serving.json"
    trial, parent = read(entry), read(source)
    baseline = parent["arms"]["k8v5"]
    timing = read(BASE / "serving-live.json")
    assert trial["phase"] == parent["phase"] == "complete"
    assert parent["build"] == trial["build"] and trial["checkpoint"] == parent["checkpoint"]
    assert (
        trial["parent_report_sha256"] == digest(source)
        and trial["parent_package_sha256"] == parent["package_sha256"]
    )
    assert trial["gpu"] == parent["gpu"] and trial["expert_policy_sha256"] == parent["policy_sha256"]
    identical_heads = sum(trial["heads"][k] == v["sha256"] for k, v in baseline["heads"].items())
    assert len(trial["heads"]) == 28 and identical_heads == trial["exact_heads"]
    rounds = []
    for i, (old, new) in enumerate(zip(baseline["rounds"], trial["rounds"], strict=True)):
        http_path = HERE / f"timed-{i}/http-result.json"
        actual = read(http_path)
        assert (
            new["workload_sha256"]
            == digest(HERE / f"timed-{i}/http-workload.json")
            == timing["rounds"]["k8v5"][i]["workload_sha256"]
        )
        assert len(old["prompt_profile"]) == len(actual["grants"]) == 1
        before = old["prompt_profile"][0]
        after = actual["grants"][0]
        assert before["rows"] == sum(s[2] for s in after["spans"]) == 795
        assert all(
            before["counters"][k] == after["native_counters"][k]
            for k in ("expert_upload_bytes", "gathered_upload_bytes", "gathered_upload_waves")
        )
        assert new["generated_ids"] == {case: r["ids"] for case, r in actual["users"].items()}
        for metric in ("ttft_p50_s", "ttft_p95_s"):
            assert actual[metric] == new[metric]
        assert actual["aggregate_tok_s"] == new["end_to_end_aggregate_tok_s"]
        profile = [
            dict(positions=grant, roundtrip_ms=d["native_roundtrip_ms"], counters=d["counts"])
            for grant, d in zip(actual["decode_grants"], actual["decode_steps"], strict=True)
        ]
        match = paired(old, dict(new, decode_profile=profile))
        cpu = new["late_cpu"]
        assert cpu["complete"] and cpu["full_width_grants"] == 30
        prompt = {}
        for label, counts, measured in (
            ("stock", before["counters"], before["cpu"]),
            ("cold_experts", after["native_counters"], after["native_process_profile"]),
        ):
            ticks = measured["ticks_per_second"]
            process = measured["process"]
            prompt[label] = dict(
                gather_prepare_s=counts["gathered_prepare_ns"] / 1e9,
                gather_wait_s=counts["gathered_wait_ns"] / 1e9,
                process_cpu_s=(process["user_ticks"] + process["system_ticks"]) / ticks,
                observed_workers=len(measured["gather_workers"]),
                process_read_bytes=measured["kernel_read_bytes"],
            )
        rounds.append(
            dict(
                http_sha256=digest(http_path),
                workload_sha256=new["workload_sha256"],
                prompt=prompt,
                prompt_upload_bytes=after["native_counters"]["expert_upload_bytes"],
                prompt_waves=after["native_counters"]["gathered_upload_waves"],
                matched_grants=match,
                identical_ids=new["ids_match_control"],
                ttft_p50_s=new["ttft_p50_s"],
                p95_ttft_s=new["ttft_p95_s"],
                ttft_speedup=old["ttft_p50_s"] / new["ttft_p50_s"],
                per_user_decode=new["continuation_median_tok_s_user"],
                aggregate_decode=new["continuation_aggregate_tok_s"],
                aggregate_decode_speedup=new["continuation_aggregate_tok_s"]
                / old["continuation_aggregate_tok_s"],
                end_to_end_aggregate=new["end_to_end_aggregate_tok_s"],
                end_to_end_speedup=new["end_to_end_aggregate_tok_s"] / old["end_to_end_aggregate_tok_s"],
                late_upload_bytes_per_step=new["late_expert_upload_bytes"] / 30,
                late_process_cores=cpu["process_cores"],
                io=new["io_delta"],
            )
        )
    assert len(rounds) == 2
    return dict(
        checkpoint=trial["checkpoint"],
        gpu=trial["gpu"],
        binary_sha256=trial["build"]["binary_sha256"],
        parent_report_sha256=digest(source),
        cold_report_sha256=digest(entry),
        overlay=trial["overlay"],
        exact_heads=identical_heads,
        quality_preserved=trial["quality_preserved"],
        rounds=rounds,
        scope="Same four Layby prompts and fixed checkpoint. Separate model loads. The cold-expert run resets expert retention before each burst. "
        "Its initial thread snapshot contained zero gather workers, so only whole-process CPU is attributable. "
        "The baseline's OpenRouter answer panel was not rerun for host backing.",
    )


if __name__ == "__main__":
    (HERE / "comparison.json").write_text(json.dumps(report(), indent=2, allow_nan=False) + "\n")
