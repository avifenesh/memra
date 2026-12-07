"""Time the dynamic convolution and vocabulary projections in two same-load crossovers."""

from pathlib import Path
import subprocess
import time

from cache_control import POSITIONS, load_mixed, natural_grades
from extent_layout import layout
from gather_affinity import observe_workers
from late_cpu import LateCPU
from placement_trial import snapshot
from projection_trial import EXPERT_WORK, cold_cache, measure_projections
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha
import transfer_trace
from visit_serving import Admission


TRACE_POSITIONS = (34, 36)


def compare_trace(activity, expected, arms):
    width = len(TRACE_POSITIONS)
    by_arm = {arm: [s for s in activity["steps"] if s["arm"] == arm] for arm in arms}
    assert all([s["position"] for s in rows] == list(TRACE_POSITIONS) for rows in by_arm.values())
    assert len(by_arm) == 2 and all(len(rows) == width for rows in by_arm.values())
    pairs = []
    for first, second in zip(*by_arm.values(), strict=True):
        assert all(first[k] == second[k] for k in ("position", "input", "output", "starting_positions"))
        for step in (first, second):
            counts = step["counters"]
            assert (counts.get("small_bf16_projections", 0), counts.get("grouped_bf16_launches", 0)) == expected[
                step["arm"]
            ]
            generic = sum(k["calls"] for k in step["kernels_by_time"] if "ink2g_sgemm_bf16_kernel" in k["kernel"])
            assert generic == {"six": 17, "seven": 1, "eight": 0}[step["arm"]]
        one, two = first["counters"], second["counters"]
        changed = [key for key in EXPERT_WORK if key not in one or key not in two or one[key] != two[key]]
        pairs.append(
            dict(
                position=first["position"],
                differing_expert_work=changed,
                kernel_ms_saved=first["kernel_ms"] - second["kernel_ms"],
                native_wall_ms_saved=first["wall_ms"] - second["wall_ms"],
                h2d_outside_kernels_ms_saved=first["h2d_outside_kernels_ms"]
                - second["h2d_outside_kernels_ms"],
                idle_ms_saved=first["idle_ms"] - second["idle_ms"],
            )
        )
    return pairs


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    protocol, parent = read(here / "armed.json"), read(here / "parent-result.json")
    cold, build = read(here / "cold-result.json"), read(here / "cache-build.json")
    reference = read(here / "serving-reference.json")
    five, router = read(here / "projection-plan.json"), read(here / "router-plan.json")
    assert parent["phase"] == cold["phase"] == "complete" and cold["quality_preserved"]
    assert (
        common["checkpoint"]
        == parent["checkpoint"]
        == cold["checkpoint"]
        == five["checkpoint"]
        == router["checkpoint"]
    )
    assert common["gpu"] == parent["gpu"] == cold["gpu"]
    assert (
        cold["parent_package_sha256"]
        == five["parent_package_sha256"]
        == parent["package_sha256"]
    )
    assert parent["protocol_sha256"] == sha(here / "armed.json")
    assert cold["parent_report_sha256"] == sha(here / "parent-result.json")
    assert cold["expert_policy_sha256"] == parent["policy_sha256"] == sha(here / "expert-policy.json")
    assert router["inputs_sha256"]["projection-plan.json"] == sha(here / "projection-plan.json")
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    assert build == parent["build"]
    verified_grants(here, members, 2304, joint=True)
    indexed = {m["case"]: m for m in members}
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    members = [dict(indexed[n], context=c) for n, c in zip(protocol["cases"], contexts, strict=True)]
    assert len(members) == 4 and sum(len(m["tokens"]) for m in members) == 795
    baseline = parent["arms"]["q8"]
    assert baseline["ready"]["full_kv_format"] == baseline["ready"]["window_kv_format"] == "q8_group32_f16_scale"
    ids = baseline["rounds"][0]["generated_ids"]
    forced = {m["case"]: reference["control_ids"][m["case"]] for m in members}
    grants = [[[slot, 0, len(m["tokens"])] for slot, m in enumerate(members)]]
    plan = router["residual"]
    assert plan["native"] == build and plan["control"] == five["rules"] + [router["next_router_rule"]]
    arms = ("six", "seven", "eight")
    pairs = (("six", "seven"), ("seven", "eight"))
    rules = {arm: plan["control"] + plan["added_rules"][:i] for i, arm in enumerate(arms)}
    expected = {arm: tuple(v) for arm, v in plan["expected_dispatch"].items()}
    assert expected == {"six": (384, 48), "seven": (400, 48), "eight": (401, 48)}
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    path = out / "c4-cold-router.json"
    data = dict(
        package_sha256=common["package_sha256"],
        gpu=common["gpu"],
        checkpoint=parent["checkpoint"],
        concurrency=4,
        cache="q8",
        timed_pairs=pairs,
        trace_arms=arms,
        directory=dest.name,
        build=build,
        phase="loading",
        rules=rules,
        measured_baseline_sha256=plan["prior_serving_sha256"],
        residual_plan_sha256=sha(here / "router-plan.json"),
        cold_result_sha256=sha(here / "cold-result.json"),
        parent_report_sha256=sha(here / "parent-result.json"),
    )
    save(path, data)
    with layout(here, dest, engine, loader, model) as physical:
        (dest / "runtime/cache-format").write_text("q8")
        try:
            probe, env = transfer_trace.prepare(here, dest)
        except (OSError, subprocess.SubprocessError) as exc:
            probe, env = dict(verified=False, error=str(exc)), {}
        data["trace"] = {"probe": probe}
        windows = []
        load = load_mixed(cfg, loader, model, physical, prices[str(width)], dest, width, contexts)
        with transfer_trace.loaded(load, env) as proc:
            assert sha(Path("/proc") / str(proc.pid) / "exe") == build["binary_sha256"]
            if env and not (dest / "trace-start.loaded").is_file():
                data["trace"]["error"] = "Native process did not load the trace library"
                env = {}
            assert not (dest / "trace-start.active").exists()
            ready = read(dest / "ready.json")["ready"]
            for field in (
                "session_contexts",
                "session_state_bytes",
                "full_kv_format",
                "window_kv_format",
                "fixed_experts",
                "decode_cache_bytes",
                "expert_preload_bytes",
                "shared_expert_upload_bytes",
                "expert_codebook",
            ):
                assert ready[field] == baseline["ready"][field], field
            data["overlay"] = read(dest / "overlay-build.json")
            assert data["overlay"] == cold["overlay"]
            assert (
                str(dest / "complete-expert-overlay/experts.safetensors")
                in (Path("/proc") / str(proc.pid) / "maps").read_text()
            )
            clients = {
                arm: Admission(
                    old.Options(proc, 64, "overlap_gather", True, 0),
                    "visit_retained_wave",
                    segmented_uploads=False,
                    projection_rules=rules[arm],
                )
                for arm in arms
            }

            measured_heads, measured_grades = {}, {}

            def heads(arm):
                if arm not in measured_heads:
                    measured_heads[arm] = quality(clients[arm], sched, members, grants, forced, positions=POSITIONS)[0]
                return measured_heads[arm]

            def grades(arm):
                if arm not in measured_grades:
                    folder = dest / ("grades-" + arm)
                    folder.mkdir()
                    measured_grades[arm] = natural_grades(here, folder, model, protocol, clients[arm], sched, members, contexts)
                return measured_grades[arm]

            data["phase"] = "checking_control"
            save(path, data)
            cold_cache(sched, proc, members[0]["tokens"][0])
            workers = snapshot(proc.pid)
            data["gather_workers"] = workers
            data["trials"] = {}
            for before, after in pairs:
                folder = dest / f"{before}-to-{after}"
                folder.mkdir()

                def publish(trial):
                    data["phase"] = "checking" if trial["phase"] == "complete" else trial["phase"]
                    data["trials"][after] = trial
                    save(path, data)

                measure_projections(here, folder, proc, sched, step, members, ids, width, clients,
                    heads(before), grades(before), observe_workers(proc.pid, workers),
                    lambda: heads(after), lambda: grades(after), publish, arms=(before, after),
                    expected_dispatch=expected,
                    late_observer=lambda: LateCPU(proc.pid, workers, users=4, prefix=34, output=64))
            uncertain = {k for k, v in baseline["heads"].items() if v["control_top_probability"] <= 0.9}
            data["quality"] = {}
            all_rounds = [row for trial in data["trials"].values() for row in trial["rounds"]]
            for arm in arms:
                answers = grades(arm)
                observed = differences(heads("six"), heads(arm))
                assert observed.keys() == baseline["heads"].keys() and len(observed) == 28
                changed = [k for k, v in observed.items() if v["sha256"] != baseline["heads"][k]["sha256"]]
                exact_answers = answers["cases"] == baseline["answer_grades"]["cases"]
                rows = [r for r in all_rounds if r["arm"] == arm]
                assert len(rows) == (4 if arm == "seven" else 2)
                exact_tokens = all(r["matched_ids"] for r in rows)
                data["quality"][arm] = dict(
                    exact_heads=28 - len(changed),
                    changed_heads=changed,
                    uncertain_heads=len(uncertain),
                    exact_uncertain_heads=len(uncertain - set(changed)),
                    answer_grades=answers,
                    exact_answer_paths=exact_answers,
                    exact_http_paths=exact_tokens,
                    measured_quality_preserved=not changed and exact_answers and exact_tokens,
                )
            if env and all(q["exact_http_paths"] for q in data["quality"].values()):
                data["phase"] = "profiling"
                save(path, data)
                recorded = all_rounds[0]["decode_profile"]
                try:
                    windows = transfer_trace.capture(proc, dest, sched, clients, members, ids, recorded,
                                                     arms=arms, positions=TRACE_POSITIONS)
                except (AssertionError, OSError, RuntimeError, ValueError) as exc:
                    data["trace"]["error"] = f"{type(exc).__name__} during captured replay: {exc}"
            elif env:
                data["trace"]["skipped"] = "A measured arm diverged from the reference token paths"
        if windows:
            try:
                activity = transfer_trace.activity_report(dest, windows)
                assert len(activity["steps"]) == len(arms) * len(TRACE_POSITIONS)
                for before, after in pairs:
                    activity[f"{before}_to_{after}"] = compare_trace(activity, expected, (before, after))
                data["trace"]["activity"] = activity
            except (AssertionError, OSError, RuntimeError, ValueError) as exc:
                data["trace"]["error"] = f"{type(exc).__name__} during activity analysis: {exc}"
    save(path, dict(data, phase="complete"))
