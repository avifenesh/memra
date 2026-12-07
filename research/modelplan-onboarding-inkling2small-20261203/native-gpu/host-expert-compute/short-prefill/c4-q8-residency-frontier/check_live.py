"""Exercise the live counter and CUPTI matching rules before native captures arrive."""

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
    write,
)
from price_live import price_case


def check():
    data = inputs()
    stock = read(STOCK)
    host = data["host"]
    old = read(SHORT / "kv-c4-k8v5/extent-backing/whole.json")["disk_backed_experts"]
    _, _, backing = policy(stock, [], host, old)
    historic_file = SHORT / "c4-q8-sharding/frontier.json"
    historic = read(historic_file)["schedules"]["decayed"]["cases"]["synchronous"][
        "late_steps"
    ]
    result = {}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        compile_binaries(work)
        for mode, width in (("solo", 1), ("joint", 4)):
            index = 0 if width == 1 else data["offsets"].index("synchronous")
            routes = data[mode][index]
            prompt = data[mode + "_prefill"][index]
            rows = replay(
                work,
                width,
                routes[None],
                host,
                stock["borrowed_decode_cache_slots"][-1],
                backing,
                prompt[None],
            )[0]
            counts = [
                dict(
                    expert_upload_bytes=int(r[:, 0].sum()),
                    expert_cache_misses=int((r[:, 0] // host.max(axis=1)).sum()),
                    pinned_retained_bytes=int(r[:, 1].sum()),
                )
                for r in rows
            ]
            if mode == "joint":
                assert len(historic) == 30
                for record, reference in zip(counts[-30:], historic, strict=True):
                    assert (
                        record["expert_upload_bytes"] == reference["gpu_weight_bytes"]
                    )
                    assert (
                        record["pinned_retained_bytes"]
                        == reference["retained_fill_bytes"]
                    )
            link = read(SHORT / "c1-q8-route-capture/target-budget.json")[
                "registered_GB_s"
            ]
            outside = 7.0
            kernel = 0.2
            windows = {}
            for i in (33, 35, 38):
                service = rows[i, :, 0]
                window = dict(
                    layers=[
                        dict(layer=layer, expert_bytes=int(v), routed_kernels_ms=kernel)
                        for layer, v in enumerate(service)
                    ],
                    kernels_outside_routed_windows_ms=outside,
                    optimistic_step_ms=dict(
                        registered_host_copy_replay=float(
                            outside + np.maximum(kernel, service / (link * 1e6)).sum()
                        )
                    ),
                )
                if i == 38:
                    window["layers"][0]["expert_bytes"] += 1
                windows[i] = (window, i != 35)
            good = price_case(
                work, data, mode, routes, range(9), counts, prompt, windows
            )
            assert (
                good["matched_tiers"] == [8]
                and good["tier_checks"][8]["all_grants"] == 63
            )
            first, second, third = good["marked_steps"]
            assert (
                "optimistic_ms" in first
                and "optimistic_ms" not in second
                and "optimistic_ms" not in third
            )
            assert (
                good["actual_route_estimated_63_grant_savings_bytes"]
                > good["previously_captured_prompt_extra_bytes"]
            )
            counts[-1]["expert_upload_bytes"] += 1
            failed = price_case(work, data, mode, routes, range(9), counts, prompt, {})
            assert (
                failed["matched_tiers"] == []
                and failed["tier_checks"][8]["all_grants"] == 62
            )
            assert "candidate_mean_late_upload_bytes" not in failed
            result[mode] = dict(
                stock_tier=8,
                matched_grants=63,
                deliberate_mismatch_rejected=True,
                mismatched_layer_or_token_excluded=True,
                example_candidate_late_GB=good["candidate_mean_late_upload_bytes"]
                / 1e9,
            )
    return dict(
        tests=result,
        historical_joint_late_grants_compared=30,
        historical_c4_sha256=sha(historic_file),
        live_code_sha256=sha(HERE / "price_live.py"),
        scope="Functional fixture covering tier identification and one-bit and token mismatches. CUDA marker values in the matching-rule test are synthetic.",
    )


if __name__ == "__main__":
    write(HERE / "live-protocol.json", check())
