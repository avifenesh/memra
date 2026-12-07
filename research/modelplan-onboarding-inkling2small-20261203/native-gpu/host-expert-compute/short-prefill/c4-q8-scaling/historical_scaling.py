"""Summarize archived singleton and four-user serving at the same KV precision."""

import hashlib
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def native(row):
    counts = row["counters"]
    return dict(wall_ms=row["roundtrip_ms"], expert_bytes=counts["expert_upload_bytes"],
                upload_calls=counts["expert_upload_calls"], launches=counts["kernel_launches"],
                misses=counts["expert_cache_misses"], router_roundtrips=counts["router_host_round_trips"])


def average(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def report():
    files = dict(single12=SHORT / "transport/native/short-c1.json",
                 single64=SHORT / "retained-transfer/divergence/native-visits/native-homes/serving-77/focused-serving.json",
                 four64=SHORT / "kv-c4-k8v5/kv-serving.json",
                 dispatch=SHORT / "c4-q5-fold-projections/projection-plan.json",
                 sharing=HERE / "expert-sharing.json")
    data = {key: json.loads(path.read_bytes()) for key, path in files.items()}
    c1, older, joint = data["single12"], data["single64"], data["four64"]
    assert len({row["checkpoint"] for row in data.values()}) == 1
    assert c1["gpu"] == older["gpu"] == joint["gpu"]
    assert c1["kv"] == older["kv"] == joint["arms"]["q8"]["ready"]["full_kv_format"]
    assert c1["kv"] == joint["arms"]["q8"]["ready"]["window_kv_format"]
    assert all(older[k] == joint[k] for k in ("placement_sha256", "policy_sha256"))
    assert c1["prompt_tokens"] == 145 and len(c1["output_ids"]) == 12
    rates = [r for r in c1["records"] if r["arm"] == "gather" and not r["warmup"]]
    assert len(rates) == 4 and all(r["tokens"] == c1["output_ids"] for r in rates)
    old_counters = {k: median(r["counters"]["decode"][k] / 11 for r in rates)
                    for k in ("kernel_launches", "expert_upload_bytes", "expert_upload_calls", "expert_cache_misses")}
    rounds = []
    for row in joint["arms"]["q8"]["rounds"]:
        assert row["peak_clients"] == 4 and row["full_width_continuation_steps"] == 30
        assert row["generated_ids"][c1["case"]][:12] == c1["output_ids"]
        steps = row["decode_profile"]
        assert len(steps) == 63 and all(len(step["positions"]) == 4 for step in steps)
        measured = [native(step) for step in steps]
        rounds.append(dict(early_11=average(measured[:11]), late_30=average(measured[-30:]),
                           late_aggregate_tok_s=row["continuation_aggregate_tok_s"],
                           median_ttft_s=row["ttft_p50_s"]))
    dispatch = [r for r in data["dispatch"]["measured_baseline"] if r["format"] == "q8"]
    assert len(dispatch) == 2 and all(r["specialized_projections"] == r["grouped_launches"] == 0 for r in dispatch)
    return dict(checkpoint=c1["checkpoint"], gpu=c1["gpu"], kv=c1["kv"],
                source_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
                single_12_output=dict(case=c1["case"], decode_tok_s=median(r["decode_tok_s"] for r in rates),
                                      intervals_per_trial=11, trials=len(rates), mean_per_step=old_counters),
                single_64_output=[{k: r[k] for k in ("arm", "case", "ttft_s", "decode_tok_s", "late_tok_s", "matches_c1", "matches_c8")}
                                  for r in older["solo"]],
                four_64_output=rounds, projection_dispatch=dispatch,
                shared_placement=older["placement_sha256"], shared_policy=older["policy_sha256"],
                single_64_build=older["native_commit"], four_64_build=joint["build"]["native_commit"],
                scope="Historical C1 numbers use one prompt. The joint numbers include that prompt and three others. "
                      "C1 and C4 were measured on different builds. The archived routes are a separate Q8 replay.")


if __name__ == "__main__":
    (HERE / "historical-scaling.json").write_text(json.dumps(report(), indent=2) + "\n")
