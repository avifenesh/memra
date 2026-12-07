"""Solve the kernel time and exposed host time budgets for recorded decode grants."""
import json
from math import isclose
from pathlib import Path
from statistics import mean

from study import HERE, SHORT, digest, marked_windows, read


def step_ms(window, layer_bytes, gb_s, kernel_fraction):
    layers = window["layers"]
    assert len(layers) == len(layer_bytes) and gb_s > 0
    return kernel_fraction * window["kernels_outside_routed_windows_ms"] + sum(
        max(layer["routed_kernels_ms"] * kernel_fraction, size / (gb_s * 1e6))
        for layer, size in zip(layers, layer_bytes, strict=True)
    )


def required_acceleration(cost_at, deadline_ms):
    if cost_at(1) <= deadline_ms:
        return 1.0
    if cost_at(0) >= deadline_ms:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if cost_at(mid) <= deadline_ms:
            lo = mid
        else:
            hi = mid
    assert isclose(cost_at(lo), deadline_ms, abs_tol=1e-9)
    return 1 / lo


def budget(samples, users, target, gb_s):
    deadline = 1000 * users / target

    def cost_at(frac):
        return mean(step_ms(w, sizes, gb_s, frac) for w, sizes in samples)

    kernel_ms = mean(w["kernel_only_ms"] for w, _ in samples)
    assert all(w["kernels_outside_routed_windows_ms"] > 0 for w, _ in samples)
    return dict(
        marked_grants=len(samples),
        required_step_ms=deadline,
        current_kernel_perfect_overlap_tok_s=1000 * users / cost_at(1),
        transfer_only_ms=cost_at(0),
        minimum_mean_transfer_MB_to_remove_even_with_free_compute=max(
            0, (cost_at(0) - deadline) * gb_s
        ),
        required_uniform_kernel_speedup_at_same_traffic=required_acceleration(cost_at, deadline),
        budgets=[
            dict(
                uniform_kernel_speedup=speed,
                ideal_layer_service_ms=cost_at(1 / speed),
                mean_ms_left_for_exposed_work=deadline - cost_at(1 / speed),
                minimum_mean_MB_to_remove_from_exposed_layers=(
                    max(0, cost_at(1 / speed) - deadline) * gb_s
                    if kernel_ms / speed <= deadline else None
                ),
                worst_marked_ms_left_for_exposed_work=min(
                    deadline - step_ms(w, sizes, gb_s, 1 / speed) for w, sizes in samples
                ),
            )
            for speed in (1, 1.5, 2, 3)
        ],
    )


def measure(live=None):
    assert required_acceleration(lambda f: 20 * f + 5, 15) == 2
    assert required_acceleration(lambda f: 20 * f + 5, 4) is None
    assert required_acceleration(lambda f: 20 * f + 5, 30) == 1
    solo, rate = marked_windows()
    joint_path = SHORT / "c4-q8-joint-shortlist/joint-ceiling.json"
    joint = read(joint_path)
    windows = {
        "solo": ([w for w, _ in solo.values()], 1, 40),
        "four": (joint["windows"]["joint_shortlist_decay"], 4, 100),
    }
    results = {}
    for name, (records, users, target) in windows.items():
        samples = [(w, [l["expert_bytes"] for l in w["layers"]]) for w in records]
        for w, sizes in samples:
            assert isclose(step_ms(w, sizes, rate, 1), w["optimistic_step_ms"]["registered_host_copy_replay"])
        results[name] = budget(samples, users, target, rate)
    report = dict(
        checkpoint=joint["checkpoint"], registered_host_GB_s=rate,
        source_sha256={str(p.relative_to(SHORT)): digest(p) for p in (
            joint_path, SHORT / "c1-q8-solo-projections/expert-windows.tsv.gz",
            SHORT / "c1-q8-solo-projections/c1-trace.json", Path(__file__).resolve()
        )},
        measured_route_scenarios=results,
        scope="Mean of four marked solo and two marked four-user grants. Each layer's exact expert transfers run at measured registered bandwidth and overlap its routed kernels completely. Outside kernels remain sequential. Positive time left is the maximum exposed host and submission time allowed by the milestone under those assumptions. Negative time is the additional saving needed. The minimum byte reduction allows removing any fraction of a byte from any transfer-bound layer or grant with no added cost. A null byte budget means kernels alone miss the deadline. Accelerations scale recorded kernel durations uniformly. These service budgets exclude long-context KV growth.",
    )
    if live is None:
        return report
    raw = read(live)
    report["live_replay_sha256"] = digest(live)
    report["live_route_counts_match"] = raw["usable_as_matched_traffic_forecast"]
    if report["live_route_counts_match"]:
        results = {}
        for layout, policies in raw["summary"].items():
            results[layout] = {}
            for policy in policies:
                samples = []
                for case, item in raw["cases"].items():
                    for step in item["layouts"][layout]["policies"][policy]["marked_steps"]:
                        window, _ = solo[(case, step["grant"])]
                        sizes = step["layer_bytes"]
                        assert step["base_matches_all_48_layer_transfers"]
                        assert isclose(step_ms(window, sizes, rate, 1), step["scenario_step_ms"])
                        samples.append((window, sizes))
                assert len(samples) == 4
                results[layout][policy] = budget(samples, 1, 40, rate)
        assert results["stock"]["lru"] == report["measured_route_scenarios"]["solo"]
        report["candidate_solo_scenarios"] = results
    return report


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
