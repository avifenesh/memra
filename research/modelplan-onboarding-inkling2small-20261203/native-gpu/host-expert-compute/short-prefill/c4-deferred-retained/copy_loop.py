"""Measure the native blocked gather on the same loaded model and four HTTP users."""

from cache_control import POSITIONS
from host_budget_serving import http_burst
from quality_helpers import differences, quality
from serving_helpers import sha
from visit_serving import Admission, summarize


MODES = {"baseline": "overlap_gather", "block256": "overlap_gather_block256"}
TRANSFER_COUNTS = ("expert_upload_bytes", "gathered_upload_bytes", "gathered_upload_waves")


def cold_start(sched, proc, token):
    event = sched.event(proc, session=0, tokens=[token], max_tokens=0, stream=False,
                        cold_decode_cache=True, decode_cache=False)
    assert event["event"] == "done" and event["prompt_tokens"] == 1 and event["tokens"] == []
    sched.reset(proc, 0)


def work_signature(row):
    slots = {user["slot"]: case for case, user in row["users"].items()}
    work = []
    for grant in row["grants"]:
        spans = sorted((slots[slot], start, length) for slot, start, length in grant["spans"])
        work.append(("prompt", spans, [grant["native_counters"].get(k) for k in TRANSFER_COUNTS]))
    for grant, step in zip(row["decode_grants"], row["decode_steps"], strict=True):
        positions = sorted((slots[slot], position) for slot, position in grant)
        work.append(("decode", positions, [step["counts"].get(k) for k in TRANSFER_COUNTS]))
    return work


def measure(here, dest, proc, old, sched, step, members, ids, forced, grants, width, baseline, observer, publish):
    assert len(members) == 4
    clients = {
        arm: Admission(old.Options(proc, 64, mode, True, 0), "visit_retained_wave",
                       segmented_uploads=False, decode_transfer=mode)
        for arm, mode in MODES.items()
    }
    result = {"modes": MODES, "phase": "quality", "rounds": []}
    publish(result)
    heads = {}
    token = members[0]["tokens"][0]
    for arm, client in clients.items():
        cold_start(sched, proc, token)
        heads[arm], _ = quality(client, sched, members, grants, forced, positions=POSITIONS)
    delta = differences(heads["baseline"], heads["block256"])
    assert set(delta) == set(baseline["heads"]) and len(delta) == 28
    result.update(logits=delta, exact_logits=sum(d["fp32_exact"] for d in delta.values()),
                  baseline_reproduced=all(d["sha256"] == baseline["heads"][k]["sha256"]
                                          for k, d in differences(heads["baseline"], heads["baseline"]).items()))
    publish(result)

    for index, arm in enumerate(("baseline", "block256", "baseline", "block256", "block256", "baseline")):
        cold_start(sched, proc, token)
        result["phase"] = "warmup" if index < 2 else "timing"
        publish(result)
        directory = dest / f"copy-{index}-{arm}"
        row = http_burst(here, directory, {"arm": arm, "profile_gather": True}, sched, clients[arm],
                         step, members, ids, width, 64, observe_prompt=observer if index >= 2 else None)
        if index < 2:
            continue
        summary = summarize(row, members, output_tokens=64, prefix_tokens=34)
        assert row["physical_slots"] == summary["peak_clients"] == 4
        work = work_signature(row)
        result["rounds"].append(dict(arm=arm, **summary, work=work,
                                     complete_counters=all(None not in counts for _, _, counts in work),
                                     prompt=[g["native_counters"] for g in row["grants"]],
                                     prompt_cpu=[g["native_process_profile"] for g in row["grants"]],
                                     workload_sha256=sha(directory / "http-workload.json")))
        publish(result)
    rounds = result["rounds"]
    result["full_width"] = all(r["full_width_continuation_steps"] == 30 for r in rounds)
    result["quality_preserved"] = (result["exact_logits"] == 28 and result["baseline_reproduced"]
                                   and all(r["matched_ids"] for r in rounds))
    result["pairs"] = []
    for control, candidate in ((rounds[0], rounds[1]), (rounds[3], rounds[2])):
        assert control["workload_sha256"] == candidate["workload_sha256"]
        result["pairs"].append({
            "matched_transfer_work": (control["complete_counters"] and candidate["complete_counters"]
                                      and control["work"] == candidate["work"]),
            "late_aggregate_speedup": candidate["continuation_aggregate_tok_s"] / control["continuation_aggregate_tok_s"],
            "whole_burst_speedup": candidate["end_to_end_aggregate_tok_s"] / control["end_to_end_aggregate_tok_s"],
            "ttft_p50_speedup": control["ttft_p50_s"] / candidate["ttft_p50_s"],
            "ttft_p95_speedup": control["ttft_p95_s"] / candidate["ttft_p95_s"],
        })
    result["phase"] = "complete"
    publish(result)
