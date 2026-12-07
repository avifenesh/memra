"""Price the traffic and kernel changes required by the four-user layer dependencies."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "c4-q8-joint-shortlist"


def price(window, rate, kernel_fraction):
    # A routed layer can hide its own transfers under its routed kernels.
    outside = kernel_fraction * window["kernels_outside_routed_windows_ms"]
    max_step = outside
    gpu_only = outside
    savings = []
    for layer in window["layers"]:
        kernels = kernel_fraction * layer["routed_kernels_ms"]
        copy_ms = layer["expert_bytes"] / (rate * 1e6)
        max_step += max(kernels, copy_ms)
        gpu_only += kernels
        # Bytes below this threshold already fit under local GPU compute.
        hideable_by_residency = max(0., copy_ms-kernels) * rate * 1e6
        savings.append((layer["layer"], hideable_by_residency))
    assert abs(gpu_only - window["kernel_only_ms"] * kernel_fraction) < 1e-6
    if kernel_fraction == 1:
        assert abs(max_step - window["optimistic_step_ms"]["registered_host_copy_replay"]) < 1e-6
    results = {}
    for throughput in (40, 60, 80, 100, 120):
        budget = 4000 / throughput
        # A lower bound assumes divisible traffic, choosing the exposed bytes first.
        removed = max(max_step - budget, 0) * rate * 1e6 if budget >= gpu_only else None
        if removed is not None:
            assert 0 <= removed <= sum(x[1] for x in savings) + 1e-5
        results[str(throughput)] = dict(budget_ms=budget, min_removed_expert_bytes=removed)
    return dict(kernel_cost_fraction=kernel_fraction, gpu_only_ms=gpu_only, ideal_layer_overlap_ms=max_step,
                min_traffic_for_targets=results, top_exposed_layers=[dict(layer=k, exposed_bytes=v)
                for k, v in sorted(savings, key=lambda row: -row[1])[:8]])


def main():
    path = PARENT / "joint-ceiling.json"
    data = json.loads(path.read_bytes())
    verified = json.loads((PARENT / "qualified-limits.json").read_bytes())
    report = PARENT / "c4-joint-shortlist.json"
    assert data["checkpoint"] == verified["checkpoint"]
    assert sha256(report.read_bytes()).hexdigest() == verified["report_sha256"]
    assert data["trace_sha256"] == verified["trace_sha256"]
    current = data["windows"]["joint_shortlist_decay"]
    rate = data["rates_GB_s"]["registered_host_copy_replay"]
    assert len(current) == 2 and all(len(w["layers"]) == 48 for w in current)
    fractions = (1., .8, .75, .7, .6, .5)
    rows = [dict(position=w["position"], recorded_expert_bytes=w["expert_bytes"],
                 cases=[price(w, rate, fraction) for fraction in fractions]) for w in current]
    ceiling = 4000 / mean(r["cases"][0]["ideal_layer_overlap_ms"] for r in rows)
    assert abs(ceiling - verified["arms"]["joint_shortlist_decay"]["ideal_layer_overlap_at_pinned_rate_tok_s"]) < 1e-6
    return dict(checkpoint=data["checkpoint"], source_sha256=sha256(path.read_bytes()).hexdigest(),
                trace_sha256=data["trace_sha256"], pinned_rate_GB_s=rate, windows=rows,
                scope="Two profiled short decode steps at C4. Current layer ordering, full local overlap, zero CPU submission cost, "
                      "uniform hypothetical kernel acceleration, and divisibly removable traffic. An infeasible target has null bytes. "
                      "Changing cross-layer dependencies or physical data placement changes the bounds.")


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
