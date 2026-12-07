"""Calculate solo and four-user decode budgets from the sponsored GPU counters."""

import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def budget():
    paths = {
        "historical": HERE / "historical-scaling.json",
        "link": HERE / "pcie-link.json",
        "transfer": HERE.parent / "c4-cold-expert-backing/decode-budget.json",
        "oracle": HERE.parent / "kv-c4-k8v5/cache-retention/c4-native-retention-report.json",
    }
    data = {name: json.loads(path.read_bytes()) for name, path in paths.items()}
    history = data["historical"]
    link = data["link"]["gpu"]
    assert link["uuid"] in history["gpu"] and link["pcie.link.gen.current"] == "5"
    assert history["checkpoint"] == data["transfer"]["checkpoint"] == data["oracle"]["checkpoint"]
    lanes = int(link["pcie.link.width.current"])
    physical = 32 * 128 / 130 * lanes / 8
    observed = data["transfer"]["historical_single_stream_h2d_GB_s"]
    solo = history["single_12_output"]
    joint = history["four_64_output"]
    bytes4 = mean(r["late_30"]["expert_bytes"] for r in joint) / 1e9
    best_cache = data["oracle"]["cases"]["synchronous"]["ideal_warm_late_floor"] / 30 / 1e9
    solo_GB = solo["mean_per_step"]["expert_upload_bytes"] / 1e9
    return dict(checkpoint=history["checkpoint"], cache=history["kv"], gpu=link,
                source_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
                line_rate_GB_s=physical, historical_copy_active_GB_s=observed,
                encoding_source="Linux v6.12 drivers/pci/pci.h PCIE_SPEED2MBS_ENC(PCIE_SPEED_32_0GT), 128/130",
                single=dict(target_tok_s=40, budget_ms=25, early_11_GB_per_step=solo_GB,
                            early_11_measured_tok_s=solo["decode_tok_s"],
                            early_11_required_speedup=40 / solo["decode_tok_s"],
                            early_11_min_copy_ms_at_line_rate=1000 * solo_GB / physical,
                            early_11_copy_ms_at_historical_rate=1000 * solo_GB / observed),
                four=dict(target_aggregate_tok_s=100, budget_ms=40,
                          measured_tok_s=[r["late_aggregate_tok_s"] for r in joint],
                          required_speedup=100 / mean(r["late_aggregate_tok_s"] for r in joint),
                          measured_late_GB_per_step=bytes4, required_link_GB_s=bytes4 / 0.040,
                          min_copy_ms_at_line_rate=1000 * bytes4 / physical,
                          copy_only_max_tok_s_at_line_rate=4 * physical / bytes4,
                          maximum_GB_per_step_at_historical_rate=observed * 0.040,
                          required_traffic_reduction_at_historical_rate=1 - observed * 0.040 / bytes4,
                          ideal_warm_cache_replay_GB_per_step=best_cache,
                          ideal_warm_cache_replay_required_link_GB_s=best_cache / 0.040),
                scope="Short prompts. C1 uses the first 11 decode intervals on one prompt. C4 uses the final 30 intervals "
                      "on four prompts. The historical copy-active rate was traced at eight users. The line-rate "
                      "calculation excludes packet overhead. The cache oracle assumes the same placement and a warm "
                      "cache on frozen synchronous Q8 routes. No target throughput is an observed serving result.")


if __name__ == "__main__":
    (HERE / "target-budget.json").write_text(json.dumps(budget(), indent=2) + "\n")
