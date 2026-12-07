"""Exercise the Q5 fold comparison through Layby and with the archived RTX data."""

from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def check(short, bench, base, shard, measured_path, output, projections=None):
    here_module = Path(__file__).resolve().parent
    sys.path[:0] = [str(here_module), str(here_module.parent / "kv-c4-k8v5"), str(shard)]
    if projections:
        sys.path.insert(0, str(projections.resolve()))
    from fold_comparison import archived_reference, compare

    measured = json.loads(measured_path.read_bytes())
    same = compare(measured, measured)
    assert same["exact_heads"] == 28 and same["low_confidence_exact_heads"] == 10
    assert all(r["matched_native_work"] == 30 for r in same["rounds"])
    negative = copy.deepcopy(measured)
    arm = negative["arms"]["k8v5"]
    arm["rounds"][0]["decode_profile"][-1]["counters"]["kernel_launches"] += 1
    arm["rounds"][1]["generated_ids"][negative["cases"][0]][55] += 1
    arm["answer_grades"]["cases"][negative["cases"][0]]["generated_ids"][-1] += 1
    matched = compare(measured, negative)
    assert not matched["measured_quality_preserved"] and matched["rounds"][0]["matched_native_work"] == 29
    assert matched["rounds"][1]["wholly_matched_prefix_tokens"] == 55
    assert sum(matched["identical_natural_answer_paths"].values()) == 3
    spec = importlib.util.spec_from_file_location("shard_fixture", shard / "check_protocol.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    def extension(here, out, common, pipe, sched, step, old, members, heads, ready, _):
        helpers = sys.modules["serving_helpers"]
        trial = sys.modules["cache_control"]
        import scheduled_serving

        config = SimpleNamespace(CAP=262144)
        phases = []
        ready.update(
            full_kv_bytes=10,
            window_kv_bytes=20,
            decode_cache_bytes=30,
            log_scaling_n_floor=8192,
            exl3_settings={"on_demand_full_kv": True},
        )
        ref = helpers.read(here / "serving-reference.json")
        ref.update(
            prompt_hashes={m["case"]: m["token_sha256"] for m in members},
            gpu=common["gpu"],
            checkpoint=common["checkpoint"],
            placement_sha256="fixture placement",
            fixed_experts=ready["fixed_experts"],
            backing=["fixture-shard"],
        )
        helpers.save(here / "serving-reference.json", ref)
        helpers.save(here / "control-qualification.json", dict(policy_sha256=ref["policy_sha256"]))
        binary_sha = helpers.sha(here / "visit-retention.native")
        build = dict(binary_sha256=binary_sha, native_commit="fixture")
        helpers.save(here / "cache-build.json", build)
        parent_id = "b" * 64
        previous = out / ("memra-mel-kv-c4-k8v5-" + parent_id[:16])
        previous.mkdir()

        @contextmanager
        def layout(here, dest, *args):
            (dest / "runtime").mkdir()
            helpers.save(dest / "weight-backing.json", {"bindings": [{"file": "fixture-shard"}]})
            yield {}, {}

        @contextmanager
        def load(cfg, loader, model, spec, price, dest, width, contexts):
            mode = (dest / "runtime/cache-format").read_text()
            phases.append(mode)
            helpers.save(
                dest / "ready.json", {"ready": dict(ready, full_kv_format=mode, window_kv_format=mode)}
            )
            yield pipe

        def quality(client, *args, **kwargs):
            observed = {k: values.copy() for k, values in heads.items()}
            if corrupt:
                observed["1-64"][0] += 0.25
                if client.projections:
                    observed["0-24"][0] += 0.25
            return observed, []

        original_write = pipe.write
        selected_grants = []

        def wire(line):
            request = json.loads(line)
            rules = request.get("small_bf16_projections", [])
            if rules:
                assert (
                    request["expert_schedule"] == "visit_retained_wave"
                    and request["segmented_uploads"] is False
                )
                assert (
                    len(request["decode_sessions"]) == 4
                    and len(rules) == 5
                    and all(rule[0] == 4 for rule in rules)
                )
                assert {r[-1] for r in rules} == {"grouped_shared_rows", "shared_weights"}
                selected_grants.append(1)
            original_write(line)
            if "decode_sessions" in request:
                pipe.reply["counters"].update(
                    small_bf16_projections=336 if rules else 0, grouped_bf16_launches=48 if rules else 0
                )

        def run(path, identity):
            trial.run(
                here,
                path,
                dict(common, package_sha256=identity),
                None,
                config,
                None,
                None,
                {"1024": {}},
                sched,
                step,
                old,
                members,
            )
            return helpers.read(path / "kv-serving.json")

        with (
            patch.object(trial, "layout", layout),
            patch.object(trial, "load_mixed", load),
            patch.object(trial, "quality", quality),
            patch.object(pipe, "write", wire),
            patch.object(trial, "natural_grades", return_value=measured["arms"]["k8v5"]["answer_grades"]),
            patch.object(trial, "observe_workers", lambda *_: lambda fn, rows: (fn(rows), {"fixture": True})),
            patch.object(scheduled_serving, "verified_grants"),
            patch.object(helpers, "ROOT", here),
        ):
            corrupt = False
            first = run(previous, parent_id)
            assert phases == ["q8", "k8v5"]
            # The two CPU stand-ins share one interpreter. Give the archived
            # fixture its own binary identity before sealing its reference.
            first["build"]["binary_sha256"] = "0" * 64
            helpers.save(previous / "kv-serving.json", first)
            reference = dict(
                package_sha256=parent_id,
                receipt_sha256=helpers.sha(previous / "kv-serving.json"),
                q8_golden_sha256=helpers.sha(previous / "q8-heads.npz"),
            )
            helpers.save(here / "fold-reference.json", reference)
            helpers.save(here / "cache-build.json", dict(build, parent_package_sha256=parent_id))
            if projections:
                plan = helpers.read(projections / "projection-plan.json")
                helpers.save(here / "projection-plan.json", dict(plan, parent_package_sha256=parent_id))
            for corrupt in (False, True):
                folder = out / f"candidate-{corrupt}"
                folder.mkdir()
                candidate = run(folder, f"candidate-{corrupt}")
                assert set(candidate["arms"]) == {"k8v5"} and not (folder / "q8-heads.npz").exists()
                comparison = candidate["fold_comparison"]
                assert comparison["measured_quality_preserved"] == (not corrupt)
                assert comparison["exact_heads"] == (27 if corrupt else 28)
                assert all(r["same_tokens"] and r["late_steps"] == 30 for r in comparison["rounds"])
                assert len({r["workload_sha256"] for r in candidate["arms"]["k8v5"]["rounds"]}) == 1
                if projections:
                    study = candidate["projection_trial"]
                    assert study["phase"] == "complete" and study["measured_quality_preserved"] == (
                        not corrupt
                    )
                    assert [r["arm"] for r in study["rounds"]] == [
                        "default",
                        "selected",
                        "selected",
                        "default",
                    ]
                    assert all(p["same_tokens"] and p["late_steps"] == 30 for p in study["pairs"])
                    from serving_summary import summarize

                    coverage = helpers.read(projections / "shape-coverage.json")
                    summary = summarize(candidate, first, coverage)
                    assert summary["full_dispatch_coverage"] and summary["measured_quality_preserved"] == (
                        not corrupt
                    )
                    altered = copy.deepcopy(candidate)
                    altered["projection_trial"]["rounds"][1]["late_dispatch_counts"] = [[335, 48]]
                    assert not summarize(altered, first, coverage)["full_dispatch_coverage"]
            if projections:
                assert selected_grants and pipe.clears == 16
            assert phases == ["q8", "k8v5", "k8v5", "k8v5"]
            for broken in (
                dict(reference, q8_golden_sha256="invalid"),
                dict(reference, receipt_sha256="invalid"),
            ):
                try:
                    archived_reference(here, broken, candidate)
                except AssertionError:
                    continue
                raise AssertionError("accepted wrong archived input")
        helpers.save(
            output,
            dict(
                scope="Linux CPU loopback HTTP/SSE and replay of the archived RTX baseline",
                loads=phases,
                timed_bursts=16 if projections else 8,
                selected_decode_grants=len(selected_grants),
                validated_default_and_selected_projection_counts=bool(projections),
                expert_cache_resets=pipe.clears,
                users=4,
                output_tokens_per_user=64,
                full_width_late_steps=30,
                archived_rtx_matching_grants=60,
                detected_wrong_full_logit=True,
                detected_changed_native_work=True,
                detected_changed_http_token=True,
                detected_changed_natural_answer_path=True,
                rejected_wrong_archive_hashes=True,
                driver_sha256=helpers.sha(base / "focused_serving.py"),
                comparison_sha256=helpers.sha(here_module / "fold_comparison.py"),
            ),
        )

    fixture.exercise(short, bench, base, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
