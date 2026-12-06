"""Isolate fixed expert placement and mutable retention at four concurrent K8/V5 requests."""

from retention_trial import run as measure_retention
from serving_helpers import read, save, sha

LOADS = (
    ("incumbent", "control", ("four_grants", "decayed")),
    ("swaps", "budget", ("four_grants", "decayed", "decayed", "four_grants")),
    ("incumbent", "control", ("decayed", "four_grants")),
)


def compare(before, after):
    assert before["workload_sha256"] == after["workload_sha256"]
    return {
        "aggregate_tok_s_ratio": after["continuation_aggregate_tok_s"]
        / before["continuation_aggregate_tok_s"],
        "median_user_tok_s_ratio": after["continuation_median_tok_s_user"]
        / before["continuation_median_tok_s_user"],
        "ttft_p50_speedup": before["ttft_p50_s"] / after["ttft_p50_s"],
        "ttft_p95_speedup": before["ttft_p95_s"] / after["ttft_p95_s"],
        "late_upload_reduction": 1
        - after["late_expert_upload_bytes"] / before["late_expert_upload_bytes"],
        "late_upload_bytes_saved": before["late_expert_upload_bytes"]
        - after["late_expert_upload_bytes"],
    }


def summarize(loads):
    first, swaps, last = loads
    assert [row["arm"] for row in loads] == ["incumbent", "swaps", "incumbent"]
    assert len({r["workload_sha256"] for row in loads for r in row["rounds"]}) == 1
    result = {}
    for prior, current in (
        ("four_grants", "four_grants"),
        ("decayed", "decayed"),
        ("four_grants", "decayed"),
    ):
        (start,) = [r for r in first["rounds"] if r["arm"] == prior]
        (end,) = [r for r in last["rounds"] if r["arm"] == prior]
        a, b = [r for r in swaps["rounds"] if r["arm"] == current]
        result[f"incumbent_{prior}_to_swaps_{current}"] = [
            compare(start, a),
            compare(end, b),
        ]
    return result


def run(
    here, out, common, engine, cfg, loader, model, prices, sched, step, old, members
):
    study = read(here / "resident-study.json")
    result = {
        "package_sha256": common["package_sha256"],
        "study_sha256": sha(here / "resident-study.json"),
        "checkpoint": common["checkpoint"],
        "gpu": common["gpu"],
        "concurrency": 4,
        "cache": "k8v5",
        "loads": [],
    }
    assert study["checkpoint"] == result["checkpoint"]
    for index, (arm, physical, order) in enumerate(LOADS):
        expected = study["arms"][arm]
        folder = out / f"{index}-{arm}"
        folder.mkdir(exist_ok=True)
        result.update(phase="measuring", active_load=index, active_policy=arm)
        save(out / "c4-fixed.json", result)
        path = folder / "c4-retention.json"
        if not path.exists() or read(path)["phase"] != "complete":
            measure_retention(
                here,
                folder,
                common,
                engine,
                cfg,
                loader,
                model,
                prices,
                sched,
                step,
                old,
                members,
                layout_arm=physical,
                expected_layout=expected,
                measured_order=order,
            )
        row = read(path)
        assert (
            row["package_sha256"] == common["package_sha256"]
            and row["checkpoint"] == study["checkpoint"]
        )
        assert (
            row["policy_sha256"] == expected["policy_sha256"]
            and row["placement_sha256"] == expected["placement_sha256"]
        )
        assert tuple(r["arm"] for r in row["rounds"]) == order
        result["loads"].append(
            {
                "arm": arm,
                "policy_sha256": row["policy_sha256"],
                "placement_sha256": row["placement_sha256"],
                "quality_preserved": row["quality_preserved"],
                "exact_logits": row["exact_logits"],
                "parent_logits_reproduced": row["parent_logits_reproduced"],
                "host_packs": row["host_packs"],
                "full_width": row["full_width"],
                "rounds": row["rounds"],
                "receipt_sha256": sha(path),
            }
        )
    result.update(
        phase="complete",
        comparisons=summarize(result["loads"]),
        quality_preserved=all(row["quality_preserved"] for row in result["loads"]),
        full_width=all(row["full_width"] for row in result["loads"]),
    )
    save(out / "c4-fixed.json", result)
