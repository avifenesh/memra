"""Invert the measured per-layer copy/compute budget on the two serving winners."""

import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
SOLO = SHORT / "c1-q8-segmented-projections"
JOINT = SHORT / "c4-q8-joint-resident"
PLACEMENT = SHORT / "c4-q8-registered-resident/occupied-context.json"
sys.path[:0] = [str(SOLO), str(SHORT / "c4-q8-residency-frontier")]
from profile_qualified import observed
from resident_windows import current


def derive(window, step_ms, speedup, bytes_per_ms):
    kernel_ms = window["kernel_only_ms"] / speedup
    outside_ms = window["kernels_outside_routed_windows_ms"] / speedup
    routed = [layer["routed_kernels_ms"] / speedup for layer in window["layers"]]
    traffic = [layer["expert_bytes"] for layer in window["layers"]]
    assert isclose(kernel_ms, outside_ms + sum(routed), abs_tol=1e-6)
    exposed_bytes = [
        max(0.0, size - run * bytes_per_ms)
        for size, run in zip(traffic, routed, strict=True)
    ]
    current_ms = kernel_ms + sum(exposed_bytes) / bytes_per_ms
    if speedup == 1:
        assert any(
            isclose(t, current_ms, abs_tol=1e-6)
            for t in window["optimistic_step_ms"].values()
        )
    avoided = None
    if kernel_ms <= step_ms:
        avoided = max(0, current_ms - step_ms) * bytes_per_ms
        # Every removed byte must be in a copy-dominated layer. Verify an allocation
        # realizes the bound without removing a byte from behind its kernel.
        remaining = avoided
        residual = list(traffic)
        for i in sorted(
            range(len(routed)), key=exposed_bytes.__getitem__, reverse=True
        ):
            take = min(remaining, exposed_bytes[i])
            residual[i] -= take
            remaining -= take
        repriced = outside_ms + sum(
            max(t, b / bytes_per_ms) for t, b in zip(routed, residual, strict=True)
        )
        assert remaining < 1e-4 and isclose(
            repriced, min(current_ms, step_ms), abs_tol=1e-6
        )
    return dict(
        marker=window["marker"],
        kernel_ms=kernel_ms,
        expert_bytes=sum(traffic),
        ideal_same_traffic_ms=current_ms,
        minimum_targeted_expert_bytes_to_avoid=avoided,
    )


def main():
    data = json.loads(PLACEMENT.read_bytes())
    rate = data["sustained_registered_link_GB_s"]
    captured, _ = current()
    solo = [w for w, _ in observed(SOLO, rate).values()]
    assert len(solo) == 4 and len(captured) == 2
    workloads = {}
    for users, reference, windows in [(1, 40, solo), (4, 100, captured)]:
        ceiling = data["contexts"][f"c{users}_256"]["layouts"][
            "trial_680_donors_1106_slots"
        ]["offsets"]["layer_local_tok_s"]["median"]
        group = {}
        for target in (reference, ceiling):
            budget = users * 1000 / target
            profiles = {}
            for factor in (1.0, 1.5, 2.0, 2.5, 3.0):
                rows = [derive(w, budget, factor, rate * 1e6) for w in windows]
                need = [r["minimum_targeted_expert_bytes_to_avoid"] for r in rows]
                profiles[str(factor)] = dict(
                    samples=rows,
                    all_samples_compute_fits=all(x is not None for x in need),
                    mean_minimum_targeted_bytes=mean(need)
                    if all(x is not None for x in need)
                    else None,
                )
            group[str(target)] = dict(
                budget_ms=budget,
                per_sample_max_required_compute_speedup=max(
                    w["kernel_only_ms"] / budget for w in windows
                ),
                compute_speedup_scenarios=profiles,
            )
        workloads[str(users)] = group
    sources = [
        PLACEMENT,
        SOLO / "c1-trace.json",
        SOLO / "expert-windows.tsv.gz",
        JOINT / "c4-joint-resident.json",
        JOINT / "expert-windows.tsv.gz",
    ]
    result = dict(
        checkpoint=data["checkpoint"],
        registered_GB_s=rate,
        workloads=workloads,
        source_sha256={
            str(p.relative_to(SHORT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        scope="Short occupied, authentic serving traces. Uniform kernel acceleration, perfect layer-local overlap, divisible optimally selected avoided expert bytes. Host preparation, launch gaps and whole-expert placement constraints would increase the cost. The expanded-placement rate is used only as a throughput target.",
    )
    (HERE / "target-costs.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
