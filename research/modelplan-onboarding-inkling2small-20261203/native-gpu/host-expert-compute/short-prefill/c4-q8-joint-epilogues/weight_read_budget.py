"""Price compulsory weight scans for this checkpoint across the range of four-user expert reuse."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def read(path):
    return json.loads(path.read_bytes())


def main():
    geometry = SHORT / "c4-q8-plane-uploads/plane-geometry.json"
    footprint = SHORT / "device-read-bandwidth/weight-footprint.json"
    bandwidth = SHORT / "device-read-bandwidth/device-bandwidth.json"
    g, f, b = map(read, (geometry, footprint, bandwidth))
    assert g["checkpoint"] == f["checkpoint"] == read(SHORT / "c4-q8-joint-shortlist/qualified-limits.json")["checkpoint"]
    assert g["experts"] == 48 * 384 and len(g["layer_bytes"]) == 48
    one_expert_per_layer = sum(sum(sum(fields) for fields in roles) for roles in g["layer_bytes"])
    solo = one_expert_per_layer * 8
    assert all(abs(w * 1e9 - solo) <= 1 for w in f["solo_selected_expert_GB_per_step"])
    assert abs(f["four_repeated_rank_expert_GB_per_step"] * 1e9 - 4 * solo) < 1
    assert b["phase"] == "complete" and "RTX PRO 6000" in str(b["gpu"])
    winning = max(b["median_read_GB_s"], key=b["median_read_GB_s"].get)
    size, blocks = winning.split("-")
    size = int(size.removesuffix("MiB")) << 20
    blocks = int(blocks.removesuffix("blocks_per_SM")) * b["SMs"]
    records = [r for r in b["raw"] if r["bytes"] == size and r["blocks"] == blocks]
    rate = median(r["bytes"] / r["event_ms"] / 1e6 for r in records)
    assert abs(rate - b["median_read_GB_s"][winning]) < 1e-7 and size > b["L2_bytes"]
    dense_upper = round(f["dense_and_emitted_logit_head_GB"] * 1e9)
    dense_lower = dense_upper - f["emitted_logit_head"]["upper_bytes"] + f["emitted_logit_head"]["lower_bytes"]
    cases = {}
    for name, users, experts in (("solo", 1, solo), ("four_identical_expert_sets", 4, solo),
                                 ("four_disjoint_expert_sets", 4, 4 * solo)):
        millisecond_range = [(w + experts) / (rate * 1e6) for w in (dense_lower, dense_upper)]
        cases[name] = dict(users=users, selected_expert_bytes=experts, ideal_scan_ms=millisecond_range,
                           scan_only_aggregate_tok_s=[users * 1000 / s for s in reversed(millisecond_range)])
    return dict(checkpoint=g["checkpoint"], median_read_GB_s=rate, benchmark_array_bytes=size,
                measured_read_trials=len(records), dense_and_emitted_head_bytes=[dense_lower, dense_upper],
                source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (geometry, footprint, bandwidth)},
                cases=cases, scope="One VRAM scan per distinct expert and shared matrix, all weights available locally, "
                    "zero inter-step cache carry, and measured streaming bandwidth. Excludes KV, activations, arithmetic, "
                    "PCIe and CPU. Four-user extremes are geometry bounds; the live route capture must establish actual overlap.")


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
