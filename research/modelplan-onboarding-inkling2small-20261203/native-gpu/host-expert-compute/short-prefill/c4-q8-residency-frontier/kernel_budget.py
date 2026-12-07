"""Account for every marked GPU kernel on each currently qualified client configuration."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def price(folder, report, receipt, arm, width, target):
    report_path = SHORT / folder / report
    verified = read(SHORT / folder / receipt)
    digest = sha256(report_path.read_bytes()).hexdigest()
    assert digest == verified["report_sha256"]
    data = read(report_path)["activity"]
    steps = [s for s in data["steps"] if s["arm"] == arm]
    assert len(steps) == (4 if width == 1 else 2)
    rows = defaultdict(lambda: [0, 0])
    by_step = []
    for step in steps:
        kernels = step["kernels_by_time"]
        assert abs(sum(r["milliseconds"] for r in kernels) - step["kernel_ms"]) < 1e-6
        for r in kernels:
            row = rows[r["kernel"]]
            row[0] += r["calls"]
            row[1] += r["milliseconds"]
        product = sum(
            r["milliseconds"] for r in kernels if "::selected_product<" in r["kernel"]
        )
        # Restrict classification to the kernel name so parameter types cannot double count conversion or attention work.
        dense = sum(
            r["milliseconds"]
            for r in kernels
            if any(
                f"::{prefix}" in r["kernel"]
                for prefix in (
                    "ink2g_solo_bf16_kernel<",
                    "ink2g_gemv_bf16_kernel<",
                    "ink2g_bf16_shared_rows_kernel<",
                    "ink2g_grouped_shared_rows_kernel<",
                )
            )
        )
        assert product > 0 and dense > 0 and product + dense <= step["kernel_ms"]
        by_step.append(
            dict(
                marker=step["marker"],
                kernel_ms=step["kernel_ms"],
                expert_product_ms=product,
                bf16_projection_ms=dense,
            )
        )
    kernel = mean(r["kernel_ms"] for r in by_step)
    products = mean(r["expert_product_ms"] for r in by_step)
    projections = mean(r["bf16_projection_ms"] for r in by_step)
    deadline = 1000 * width / target
    scenarios = {}
    for name, accelerated in (
        ("expert_products", products),
        ("bf16_projections", projections),
        ("both", products + projections),
    ):
        other = kernel - accelerated
        remains = deadline - other
        scenarios[name] = dict(
            mean_kernel_ms_at_2x=other + accelerated / 2,
            available_exposed_host_ms_at_2x=deadline - other - accelerated / 2,
            minimum_speedup_at_zero_exposed_host_time=accelerated / remains
            if remains > 0
            else None,
        )
    return dict(
        report_sha256=digest,
        source_activity_sha256=data["activity_sha256"],
        steps=by_step,
        measured_mean_kernel_ms=kernel,
        target_tok_s=target,
        target_ms=deadline,
        serial_kernel_only_tok_s=1000 * width / kernel,
        hypotheticals=scenarios,
        kernel_names=[
            dict(name=k, mean_calls=v[0] / len(steps), mean_ms=v[1] / len(steps))
            for k, v in sorted(rows.items(), key=lambda pair: -pair[1][1])
        ],
    )


if __name__ == "__main__":
    result = dict(
        solo=price(
            "c1-q8-segmented-projections",
            "c1-trace.json",
            "original-client-check.json",
            "tuned",
            1,
            40,
        ),
        joint=price(
            "c4-q8-joint-shortlist",
            "c4-joint-shortlist.json",
            "http-verification.json",
            "joint_shortlist_decay",
            4,
            100,
        ),
        scope="All reported kernel intervals for the current qualified paths on four singleton and two joint marked steps. The arithmetic holds all other kernel durations fixed and explicitly leaves a budget for exposed CPU, transfers and submission. A negative budget misses the milestone even with zero exposed host time.",
    )
    (HERE / "kernel-budget.json").write_text(json.dumps(result, indent=2) + "\n")
    for label in ("solo", "joint"):
        print(
            label,
            result[label]["measured_mean_kernel_ms"],
            result[label]["hypotheticals"]["both"],
        )
