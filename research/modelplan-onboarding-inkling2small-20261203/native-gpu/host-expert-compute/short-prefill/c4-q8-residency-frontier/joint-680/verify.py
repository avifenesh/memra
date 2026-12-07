"""Recalculate both placement comparisons from the actual four-user client timestamps."""

import json
from math import isclose
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent.parent
sys.path.insert(0, str(SHORT / "c4-q8-residual-projections"))
from verify_serving import verify_burst


def verify(root, report, stock, proof, package):
    assert (
        report["package_sha256"] == package
        and report["cache"] == "q8"
        and report["checkpoint"] == proof["checkpoint"]
    )
    assert (
        report["phase"] == "complete"
        and report["serving_control"]["arm"] == "joint_shortlist_decay"
    )
    loads = report["loads"]
    assert [l["arm"] for l in loads] == ["control", "expanded", "control"] and len(
        {l["directory"] for l in loads}
    ) == 3
    ids = stock["rounds"][0]["generated_ids"]
    ref_heads = stock["heads"]
    weak = {k for k, v in ref_heads.items() if v["control_top_probability"] <= 0.9}
    records, quality = [], []
    for i, load in enumerate(loads):
        assert load["order"] == i and len(load["rounds"]) == 2
        assert (
            load["placement_sha256"]
            == proof[
                "candidate_placement_sha256" if i == 1 else "source_placement_sha256"
            ]
        )
        assert load["ready"]["session_contexts"] == [262144, 820, 820, 820]
        for field in (
            "session_state_bytes",
            "full_kv_format",
            "window_kv_format",
            "shared_expert_upload_bytes",
        ):
            assert load["ready"][field] == stock["ready"][field]
        assert load["ready"]["fixed_experts"] == (
            6614 - proof["extra_slots"] if i == 1 else 6614
        )
        assert (
            load["overlay"]["count"] == (443 + proof["extra_slots"] if i == 1 else 443)
            and load["overlay"]["planes"] == 12 * load["overlay"]["count"]
        )
        if i == 1:
            assert (
                load["policy_sha256"] == proof["native_policy_sha256"]
                and load["overlay"]["payload_bytes"]
                == proof["expected_overlay_payload_bytes"]
            )
        directory = Path(load["directory"])
        assert directory.name == load["directory"] and directory.name.startswith(
            "model-"
        )
        sampled = []
        for index, row in enumerate(load["rounds"], 1):
            assert (
                row["arm"] == load["arm"]
                and row["late_cpu"]["complete"]
                and row["late_cpu"]["full_width_grants"] == 30
            )
            folder = root / directory / f"http-{index}"
            result = verify_burst(root, folder, row, ids)
            raw = json.loads((folder / "http-result.json").read_bytes())
            assert row["exact_paths"] == result["matched_tokens"]
            assert (
                len(raw["decode_grants"])
                == len(raw["decode_steps"])
                == len(row["decode_profile"])
                == 63
            )
            for positions, step, profile in zip(
                raw["decode_grants"],
                raw["decode_steps"],
                row["decode_profile"],
                strict=True,
            ):
                assert (
                    positions == profile["positions"]
                    and step["counts"] == profile["counters"]
                )
            late = [v["counts"] for v in raw["decode_steps"][-30:]]
            assert all(
                c["joint_q8_layers"] == 48
                and c["small_bf16_projections"] == 401
                and c["grouped_bf16_launches"] == 48
                for c in late
            )
            assert row["late_expert_upload_bytes"] == sum(
                c["expert_upload_bytes"] for c in late
            )
            assert isclose(
                raw["aggregate_tok_s"], row["end_to_end_aggregate_tok_s"], rel_tol=1e-9
            )
            result.update(
                late_upload_bytes=row["late_expert_upload_bytes"],
                end_to_end_aggregate_tok_s=raw["aggregate_tok_s"],
                gather_prepare_ms=sum(c["gathered_prepare_ns"] for c in late) / 30e6,
                retained_prepare_ms=sum(c["pinned_retained_prepare_ns"] for c in late)
                / 30e6,
            )
            cpu = row["late_cpu"]
            workers = [v for t, v in cpu["task_deltas"].items() if t != "process"]
            assert cpu["gather_worker_count"] == len(workers)

            def cores(tasks):
                return (
                    sum(w["user_ticks"] + w["system_ticks"] for w in tasks)
                    / cpu["ticks_per_second"]
                    / (cpu["wall_ns"] / 1e9)
                )

            process_cores = cores([cpu["task_deltas"]["process"]])
            assert isclose(process_cores, cpu["process_cores"], rel_tol=1e-9)
            if workers:
                assert isclose(cores(workers), cpu["gather_worker_cores"], rel_tol=1e-9)
            else:
                assert cpu["gather_worker_cores"] is None
            result.update(
                worker_count=len(workers),
                gather_worker_cores=cpu["gather_worker_cores"],
                process_cores=process_cores,
            )
            sampled.append(result)
        assert set(load["heads"]) == set(ref_heads) and len(ref_heads) == 28
        exact = {
            k for k, h in load["heads"].items() if h["sha256"] == ref_heads[k]["sha256"]
        }
        natural = load["grades"]["cases"] == stock["answer_grades"]["cases"]
        paths = all(s["matched_tokens"] for s in sampled)
        fresh = dict(
            exact_heads=len(exact),
            uncertain_heads=len(weak),
            exact_uncertain_heads=len(exact & weak),
            matched_natural_paths=natural,
            matched_64_token_paths=paths,
            preserved=len(exact) == 28 and paths and natural,
        )
        assert fresh == load["quality"]
        if paths:
            marked = load["activity"]["steps"]
            assert [(s["arm"], s["position"]) for s in marked] == [
                (load["arm"], 34),
                (load["arm"], 36),
            ]
            for s in marked:
                assert (
                    s["counters"]["joint_q8_layers"] == 48
                    and s["input"]
                    and len(s["output"]) == 4
                )
        records.append(sampled)
        quality.append(fresh)
    assert report["quality_preserved"] == all(q["preserved"] for q in quality)
    assert (
        loads[0]["policy_sha256"] == loads[-1]["policy_sha256"]
        and loads[0]["overlay"] == loads[-1]["overlay"]
    )
    comparisons = []
    for index in (0, 2):
        for a, b in zip(records[index], records[1], strict=True):
            comparisons.append(
                dict(
                    control_order=index,
                    aggregate_speedup=b["continuation_aggregate_tok_s"]
                    / a["continuation_aggregate_tok_s"],
                    ttft_change_s=b["ttft_p50_s"] - a["ttft_p50_s"],
                    late_H2D_saved_bytes=a["late_upload_bytes"]
                    - b["late_upload_bytes"],
                    end_to_end_speedup=b["end_to_end_aggregate_tok_s"]
                    / a["end_to_end_aggregate_tok_s"],
                )
            )
    assert len(report["comparisons"]) == len(comparisons)
    for row, fresh in zip(report["comparisons"], comparisons, strict=True):
        assert row.keys() == fresh.keys() and all(
            isclose(row[k], v, rel_tol=1e-9, abs_tol=1e-9) for k, v in fresh.items()
        )
    marked_pairs = []
    if all(q["matched_64_token_paths"] for q in quality):
        for index in (0, 2):
            for a, b in zip(
                loads[index]["activity"]["steps"],
                loads[1]["activity"]["steps"],
                strict=True,
            ):
                same = all(
                    a[k] == b[k]
                    for k in ("input", "output", "starting_positions", "position")
                )
                row = dict(
                    control_order=index, position=a["position"], matched_grant=same
                )
                if same:
                    for key in (
                        "wall_ms",
                        "kernel_ms",
                        "idle_ms",
                        "h2d_outside_kernels_ms",
                    ):
                        row[key + "_saved"] = a[key] - b[key]
                    row["upload_bytes_saved"] = (
                        a["counters"]["expert_upload_bytes"]
                        - b["counters"]["expert_upload_bytes"]
                    )
                marked_pairs.append(row)
    return dict(
        package_sha256=package,
        quality=quality,
        rounds=records,
        comparisons=comparisons,
        matched_activity=marked_pairs,
        verified_client_turns=24,
        verified_late_decode_grants=180,
        faster_in_every_comparison=all(
            row["aggregate_speedup"] > 1 for row in comparisons
        ),
        quality_preserved=report["quality_preserved"],
    )
