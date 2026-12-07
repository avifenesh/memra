"""Price the sequential MoE layer boundaries using complete measured CPU work per layer."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent


def required_cpu_speedup(observations, target_ms):
    """Scale only the measured CPU time. All H2D bytes and layer boundaries stay fixed."""
    copy_only = sum(weight+output for weight,output,_ in observations[0])
    if copy_only > target_ms:
        return None
    def elapsed(factor):
        return median(sum(max(weight,cpu/factor)+output for weight,output,cpu in trial)
                      for trial in observations)
    if elapsed(1) <= target_ms:
        return 1.
    low,high = 1.,2.
    while elapsed(high)>target_ms:
        high *= 2
        if high>2**50:
            return None
    for _ in range(48):
        mid = (low+high)/2
        if elapsed(mid)>target_ms:
            low = mid
        else:
            high = mid
    return high


def price(receipt, traffic, rate, case):
    outputs = {}
    layers = traffic["cases"][case]
    sample = receipt["cases"][case]
    control = sum(l["gpu_control_bytes"] for l in layers)/(rate*1e6)
    copy_after = sum(l["gpu_remaining_weight_bytes"]+l["cpu_result_bytes"] for l in layers)/(rate*1e6)
    for arm in sample["median_ms"]:
        rows = [r for r in sample["raw"] if arm == f't{r["threads"]}-p{r["panels"]}' and
                not r["cold"]["major_faults"] and not r["warm"]["major_faults"]]
        modes = {}
        for mode in ("cold","warm"):
            totals, selective, exposed, observations = [], [], [], []
            for row in rows:
                cpu = dict(zip(sample["layer_ids"],[t/1e6 for t in row[mode]["layer_ns"]]))
                assert len(cpu) == len(row[mode]["layer_ns"]) == sample["layers"]
                independent, chosen = 0., 0.
                charges = []
                for l in layers:
                    ms_per_byte = 1/(rate*1e6)
                    cpu_result = l["cpu_result_bytes"]*ms_per_byte
                    remaining = l["gpu_remaining_weight_bytes"]*ms_per_byte
                    on_gpu = l["gpu_control_bytes"]*ms_per_byte
                    # The result must return after the kernel has finished its CPU batch.
                    per_layer = max(remaining,cpu.get(l["layer"],0.)) + cpu_result
                    charges.append((remaining,cpu_result,cpu.get(l["layer"],0.)))
                    independent += per_layer
                    chosen += min(per_layer,on_gpu)
                totals.append(independent)
                selective.append(chosen)
                exposed.append(independent-copy_after)
                observations.append(charges)
            modes[mode] = dict(all_assigned_layers_ms=median(totals),
                paper_aggregate_tok_s=4000/median(totals),cpu_dependency_ms_above_remaining_copy=median(exposed),
                uniform_cpu_speedup_to_match_copy_control=required_cpu_speedup(observations,control),
                uniform_cpu_speedup_for_40ms=required_cpu_speedup(observations,40.),
                per_layer_hindsight_choice_ms=median(selective),per_layer_hindsight_aggregate_tok_s=4000/median(selective))
        outputs[arm] = modes
    return dict(copy_control_ms=control, copy_after_assignment_ms=copy_after,
                copy_control_aggregate_tok_s=4000/control, arms=outputs)


def main():
    traffic_path = HERE/"layer-traffic.json"
    traffic = json.loads(traffic_path.read_bytes())
    transport = json.loads((HERE.parent/"c4-q8-scaling/target-budget.json").read_bytes())
    rates = dict(registered_copy=traffic["registered_GB_s"],historical_C8=transport["historical_copy_active_GB_s"])
    result = dict(checkpoint=traffic["checkpoint"],traffic_sha256=sha256(traffic_path.read_bytes()).hexdigest(),
        rates_GB_s=rates, hosts={},scope="Conditional per-step model with fully overlapped CPU arithmetic and "
        "weight transfers within each MoE layer, then an FP32 rank return. No GPU kernels, input download "
        "time or other host overhead charged. Layers wait for their rank results; cross-layer expert "
        "prefetch or speculative routing would require a different bound. Per-layer choices use hindsight. "
        "Wall-clock CPU samples are measurements. Predicted tok/s are not end-to-end service results.")
    for name in ("linux-qualification.json","cpu-shards.json"):
        source = HERE/name
        if not source.is_file():
            continue
        data = json.loads(source.read_bytes())
        if data["phase"] != "complete":
            continue
        assert data["assignments_sha256"] == traffic["assignments_sha256"] and data["checkpoint"] == traffic["checkpoint"]
        host = dict(receipt_sha256=sha256(source.read_bytes()).hexdigest(),cases={})
        for case in data["cases"]:
            host["cases"][case] = {label:price(data,traffic,rate,case) for label,rate in rates.items()}
        result["hosts"][data["host"]] = host
    dst = HERE/"overlap-bounds.json"
    with NamedTemporaryFile("w",dir=HERE,delete=False) as tmp:
        json.dump(result,tmp,indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(dst)


if __name__ == "__main__":
    main()
