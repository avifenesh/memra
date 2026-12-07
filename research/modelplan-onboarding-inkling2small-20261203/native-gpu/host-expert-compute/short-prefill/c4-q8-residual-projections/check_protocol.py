"""Exercise both residual projection crossovers through the four-user Layby HTTP route."""

from contextlib import contextmanager
import copy
import importlib.util
import json
import mmap
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch


def check(short, bench, base, shard, output):
    here_source = Path(__file__).resolve().parent
    study = here_source.parent / "c4-q5-fold-projections"
    retained = here_source.parent / "c4-deferred-retained"
    sys.path[:0] = [
        str(p.resolve())
        for p in (study, shard, retained, retained / "cupti", here_source.parent / "kv-c4-k8v5")
    ]
    spec = importlib.util.spec_from_file_location("shard_fixture", shard / "check_protocol.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    def extension(here, out, common, pipe, sched, step, old, members, heads, ready, _):
        helpers = sys.modules["serving_helpers"]
        sys.modules["extent_layout"] = SimpleNamespace(layout=None)
        driver = here_source / "focused_serving.py"
        trial = fixture.load("stack_driver", driver)
        expected = {"six": (384, 48), "seven": (400, 48), "eight": (401, 48)}
        ready["decode_cache_bytes"] = 5
        parent = helpers.read(here / "parent-result.json")
        original = parent["arms"]["k8v5"]
        build = dict(parent_package_sha256=parent["package_sha256"],
                     binary_sha256=helpers.sha(here / "visit-retention.native"))
        parent["build"] = build
        parent["arms"]["q8"] = parent["arms"].pop("k8v5")
        ready.update(full_kv_format="q8_group32_f16_scale", window_kv_format="q8_group32_f16_scale")
        original["ready"] = ready
        grades = {
            case: {"correct": True, "generated_ids": seq}
            for case, seq in original["rounds"][0]["generated_ids"].items()
        }
        original["answer_grades"] = {"cases": grades, "correct": 4}
        for k, v in original["heads"].items():
            v["control_top_probability"] = 0.5 if k.endswith("-64") else 0.95
        helpers.save(here / "parent-result.json", parent)
        overlay = dict(count=443, planes=5316, shard_sha256="fixture")
        helpers.save(
            here / "cold-result.json",
            dict(
                phase="complete",
                quality_preserved=True,
                checkpoint=common["checkpoint"],
                gpu=common["gpu"],
                parent_package_sha256=parent["package_sha256"],
                parent_report_sha256=helpers.sha(here / "parent-result.json"),
                expert_policy_sha256=parent["policy_sha256"],
                overlay=overlay,
            ),
        )
        shutil.copyfile(
            short / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json",
            here / "expert-policy.json",
        )
        helpers.save(here / "cache-build.json", build)
        plan = helpers.read(study / "projection-plan.json")
        helpers.save(
            here / "projection-plan.json", dict(plan, parent_package_sha256=parent["package_sha256"])
        )
        evidence = here_source / "residual-plan.json"
        ruler = helpers.read(evidence)
        ruler["residual"]["native"] = build
        ruler["inputs_sha256"]["projection-plan.json"] = helpers.sha(here / "projection-plan.json")
        helpers.save(here / "router-plan.json", ruler)

        @contextmanager
        def layout(here, dest, *args):
            (dest / "runtime").mkdir()
            yield {}

        @contextmanager
        def native(cfg, loader, model, physical, price, dest, width, contexts):
            assert (dest / "runtime/cache-format").read_text() == "q8"
            folder = dest / "complete-expert-overlay"
            folder.mkdir()
            mapped = folder / "experts.safetensors"
            mapped.write_bytes(bytes(4096))
            helpers.save(dest / "overlay-build.json", overlay)
            helpers.save(dest / "ready.json", {"ready": ready})
            with mapped.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ):
                yield pipe

        wire_write = pipe.write
        counted = {6: 0, 7: 0, 8: 0}

        def wire(raw):
            req = json.loads(raw)
            wire_write(raw)
            if "decode_sessions" in req:
                requested = req.get("small_bf16_projections", [])
                n = len(requested)
                assert len(req["decode_sessions"]) == 4 and n in counted
                assert req["expert_schedule"] == "visit_retained_wave" and req["segmented_uploads"] is False
                assert [4, 4608, 384, "shared_weights"] in requested
                assert ([4, 4608, 32, "grouped_shared_rows"] in requested) == (n >= 7)
                assert ([4, 4608, 200058, "shared_weights"] in requested) == (n == 8)
                counted[n] += 1
                calls, groups = expected[{6: "six", 7: "seven", 8: "eight"}[n]]
                if n == 6 and missed:
                    calls = 336
                pipe.reply["counters"].update(
                    small_bf16_projections=calls, grouped_bf16_launches=groups
                )

        def heads_for(client, *args, **kw):
            response = {k: v.copy() for k, v in heads.items()}
            if perturb and len(client.projections.get(4, ())) == 8:
                response["0-64"][0] += 0.25
            return response, []

        def grades_for(here, dest, model, protocol, client, *args):
            answer = copy.deepcopy(original["answer_grades"])
            if perturb and len(client.projections.get(4, ())) == 8:
                answer["cases"][next(iter(grades))]["generated_ids"].append(17)
            return answer

        phases = []
        raw_save = helpers.save

        def save(path, r):
            if path.name == "c4-cold-router.json":
                assert r["phase"] != "complete" or (
                    set(r["quality"]) == set(expected) and all(v["phase"] == "complete" for v in r["trials"].values()))
                phases.append(r["phase"])
            raw_save(path, r)

        with (
            patch.object(trial, "layout", layout),
            patch.object(trial, "load_mixed", native),
            patch.object(trial, "verified_grants"),
            patch.object(trial, "quality", heads_for),
            patch.object(trial, "natural_grades", grades_for),
            patch.object(trial, "save", save),
            patch.object(trial.transfer_trace, "prepare", return_value=({"verified": False}, {})),
            patch.object(trial, "observe_workers", lambda *_: lambda f, x: (f(x), {"fixture": True})),
            patch.object(pipe, "write", wire),
        ):
            for perturb, missed in ((False, False), (True, False), (False, True)):
                try:
                    trial.run(
                        here, out, common, None, None, None, None, {"1024": {}}, sched, step, old, members
                    )
                except AssertionError as exc:
                    if missed and exc.args and exc.args[0] == ("six", {(336, 48)}, (384, 48)):
                        continue
                    raise
                assert not missed
                report = helpers.read(out / "c4-cold-router.json")
                launcher = fixture.load("verify_outer_projection", here_source.parent / "c4-decayed-retention/run.py")
                launcher.verify_projection_result(report)
                malformed = copy.deepcopy(report)
                malformed["trials"]["eight"]["rounds"].pop()
                try:
                    launcher.verify_projection_result(malformed)
                except AssertionError:
                    pass
                else:
                    raise AssertionError("launcher accepted a missing timed burst")
                assert report["phase"] == "complete" and set(report["trials"]) == {"seven", "eight"}
                for arm in ("six", "seven"):
                    assert report["quality"][arm]["measured_quality_preserved"]
                candidate = report["quality"]["eight"]
                assert candidate["measured_quality_preserved"] == (not perturb)
                assert candidate["exact_heads"] == (27 if perturb else 28) and candidate["exact_uncertain_heads"] == (
                    3 if perturb else 4
                )
                assert candidate["exact_answer_paths"] == (not perturb)
                rows = [r for segment in report["trials"].values() for r in segment["rounds"]]
                assert len(rows) == 8
                assert all(
                    r["late_cpu"]["complete"] and r["full_width_continuation_steps"] == 30
                    for r in rows
                )
        trace = []
        positions = trial.TRACE_POSITIONS
        for arm, (calls, groups) in expected.items():
            for pos in positions:
                trace.append(
                    dict(
                        arm=arm,
                        position=pos,
                        input=[1, 2, 3, 4],
                        output=[5, 6, 7, 8],
                        starting_positions=[pos] * 4,
                        kernel_ms=calls,
                        wall_ms=calls + 5,
                        h2d_outside_kernels_ms=2,
                        idle_ms=3,
                        kernels_by_time=[dict(kernel="ink2g_sgemm_bf16_kernel", calls={"six": 17, "seven": 1, "eight": 0}[arm])],
                        counters=dict.fromkeys(trial.EXPERT_WORK, 1)
                        | dict(small_bf16_projections=calls, grouped_bf16_launches=groups),
                    )
                )
        trace[-1]["counters"]["expert_upload_bytes"] += 1
        pairs = trial.compare_trace({"steps": trace}, expected, ("seven", "eight"))
        assert [p["differing_expert_work"] for p in pairs] == [[]] * (len(positions) - 1) + [["expert_upload_bytes"]]
        assert all(not p["differing_expert_work"] for p in trial.compare_trace({"steps": trace}, expected, ("six", "seven")))
        trace[-1]["kernels_by_time"][0]["calls"] = 1
        try:
            trial.compare_trace({"steps": trace}, expected, ("seven", "eight"))
        except AssertionError:
            pass
        else:
            raise AssertionError("an unexpected generic vocabulary launch was accepted")
        helpers.save(
            output,
            dict(
                driver_sha256=helpers.sha(driver),
                launcher_sha256=helpers.sha(here_source.parent / "c4-decayed-retention/run.py"),
                physical_q8_format_checked=True,
                plan_sha256=helpers.sha(evidence),
                full_width_late_grants=sum(r["full_width_continuation_steps"] for r in rows),
                quality_cases_exercised=True,
                fallback_census_exercised=True,
                trace_markers=len(trace),
                timed_bursts_per_complete_trial=8,
                full_width_steps_each=30,
                users=4,
                observed_wire_calls=counted,
                missing_router_dispatch_rejected=True,
                changed_low_confidence_head_detected=True,
                changed_full_answer_trajectory_detected=True,
                trace_expert_work_mismatch_detected=True,
                complete_only_after_quality=True,
                scope="Real loopback HTTP/SSE, native fixture and Linux CPU counters",
            ),
        )

    fixture.exercise(short, bench, base, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
