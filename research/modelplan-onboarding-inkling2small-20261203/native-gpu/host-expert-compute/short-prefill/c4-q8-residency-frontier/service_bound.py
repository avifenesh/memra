"""Price the gap between causal routing and future-aware residency at equal GPU bytes."""

import sys
from pathlib import Path
import tempfile
import numpy as np

from frontier import (
    HERE,
    SHORT,
    STOCK,
    compile_binaries,
    inputs,
    policy,
    read,
    replay,
    sha,
    spread,
    write,
)

sys.path.insert(0, str(SHORT / "kv-c4-k8v5/cache-retention"))
from oracle import min_reads


def ideal_traffic(routes, costs, capacities):
    """Thirty-grant minimum host reads with free initial residency and unrestricted bypass."""
    sums = np.zeros((len(routes), 48), dtype=np.int64)
    for case, trajectory in enumerate(routes):
        for layer, (sizes, cap) in enumerate(zip(costs, capacities, strict=True)):
            fixed = sizes == 0
            unit = int(sizes.max())
            assert np.all(fixed | (sizes == unit))
            visits = [
                {int(e) for e in picks.ravel() if not fixed[e]}
                for picks in trajectory[-30:, layer]
            ]
            sums[case, layer] = min_reads(visits, cap, warm=True) * unit
    return sums


def study():
    samples = inputs()
    baseline = read(STOCK)
    study_file = HERE / "prefill-first.json"
    prior = read(study_file)
    donors = [tuple(r) for r in prior["cold_donor_ranking"]]
    sizes = samples["host"]
    extent = read(SHORT / "kv-c4-k8v5/extent-backing/whole.json")
    layout_file = SHORT / "c4-q8-host-packs/weight-layout.json"
    layout = read(layout_file)
    shared = sum(layout["shared_bytes_by_layer"]) + layout["output_head"]["lower_bytes"]
    bandwidth_file = SHORT / "device-read-bandwidth/device-bandwidth.json"
    device = max(read(bandwidth_file)["median_read_GB_s"].values())
    target = SHORT / "c1-q8-route-capture/target-budget.json"
    link = read(target)["registered_GB_s"]
    assert layout["checkpoint"] == prior["checkpoint"] and np.array_equal(
        sizes.max(axis=1), layout["expert_bytes_by_layer"]
    )
    arms = {}
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        compile_binaries(work)
        for width, mode in [(1, "solo"), (4, "joint")]:
            routes = samples[mode]
            unique = np.asarray(
                [
                    [
                        [len(set(p.ravel().tolist())) for p in step]
                        for step in cohort[-30:]
                    ]
                    for cohort in routes
                ]
            )
            reads = shared + (unique * sizes.max(axis=1)).sum(axis=2)
            budgets = {}
            for n in (0, 680, len(donors)):
                rules, costs, backing = policy(
                    baseline, donors[:n], sizes, extent["disk_backed_experts"]
                )
                capacities = rules["borrowed_decode_cache_slots"][-1]
                counts = replay(
                    work,
                    width,
                    routes,
                    costs,
                    capacities,
                    backing,
                    samples[mode + "_prefill"],
                )
                causal = counts[:, -30:, :, 0].sum(axis=2)
                perfect = ideal_traffic(routes, costs, capacities).sum(axis=1) / 30
                current = causal.mean(axis=1)
                assert (
                    np.all(perfect <= current)
                    and abs(
                        current.mean() / 1e9
                        - prior["arms"][str(n)][mode]["late_GB"]["mean"]
                    )
                    < 1e-8
                )
                device_time = reads / (device * 1e6)
                causal_time = np.maximum(device_time, causal / (link * 1e6)).mean(
                    axis=1
                )
                lower_time = np.maximum(
                    device_time.mean(axis=1), perfect / (link * 1e6)
                )
                assert np.all(lower_time <= causal_time + 1e-9)
                budgets[str(n)] = dict(
                    causal_mean_host_GB=spread(current / 1e9),
                    warm_future_aware_min_host_GB=spread(perfect / 1e9),
                    additional_avoidable_GB_under_perfect_information=spread(
                        (current - perfect) / 1e9
                    ),
                    mean_weight_reads_GB=spread(reads.mean(axis=1) / 1e9),
                    weight_read_only_ms=spread(device_time.mean(axis=1)),
                    causal_ideal_overlap_ms=spread(causal_time),
                    causal_ideal_overlap_tok_s=spread(width * 1000 / causal_time),
                    future_aware_ideal_overlap_lower_ms=spread(lower_time),
                    future_aware_ideal_overlap_ceiling_tok_s=spread(
                        width * 1000 / lower_time
                    ),
                    warm_minimum_host_bytes_at_sync=float(perfect[0])
                    if mode == "joint"
                    else None,
                )
            if mode == "joint":
                ref = read(SHORT / "device-read-bandwidth/weight-footprint.json")
                expected = ref["scenarios"]["perfect_foresight_warm_slots"][
                    "host_expert_GB_per_step"
                ]
                assert (
                    samples["offsets"][0] == "synchronous"
                    and abs(
                        budgets["0"]["warm_minimum_host_bytes_at_sync"] / 1e9 - expected
                    )
                    < 1e-9
                )
            arms[mode] = budgets
    return dict(
        checkpoint=layout["checkpoint"],
        source_sha256={
            p.name: sha(p) for p in (study_file, layout_file, bandwidth_file, target)
        },
        measured_peak_read_GB_s=device,
        measured_registered_copy_GB_s=link,
        shared_weights_bytes=shared,
        arms=arms,
        scope="Short-context archive. Exactly one device-memory read per distinct selected expert and shared matrix per step, including the emitted logit head. The warm future-aware scheduling relaxation gets arbitrary initial cache contents, exact future routes, bypass, and per-layer capacity. The optimistic two-resource scenario assumes the measured streaming rates and perfect overlap across all layers. KV, activation traffic, compute, host work, submissions, and time spent populating the initial cache are excluded. Results apply to these workloads and model assumptions.",
    )


if __name__ == "__main__":
    result = study()
    write(HERE / "service-bound.json", result)
    for mode, arms in result["arms"].items():
        for n, row in arms.items():
            print(
                mode,
                n,
                *[
                    round(row[key]["mean"], 3)
                    for key in (
                        "causal_mean_host_GB",
                        "warm_future_aware_min_host_GB",
                        "causal_ideal_overlap_tok_s",
                        "future_aware_ideal_overlap_ceiling_tok_s",
                    )
                ],
            )
