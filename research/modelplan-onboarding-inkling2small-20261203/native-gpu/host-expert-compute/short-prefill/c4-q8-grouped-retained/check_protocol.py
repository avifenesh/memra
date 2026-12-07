"""Exercise cumulative dispatch, client timings and failure checks on the Linux CPU."""

from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def check(short, bench, base, shard, output):
    studies = HERE.parent
    retained, projections = studies / "c4-deferred-retained", studies / "c4-q5-fold-projections"
    sys.path[:0] = list(map(str, (projections, shard, retained, retained / "cupti", studies / "kv-c4-k8v5", base)))
    spec = importlib.util.spec_from_file_location("fixture", shard / "check_protocol.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    def extension(here, out, common, pipe, sched, step, old, members, heads, ready, _):
        h = sys.modules["serving_helpers"]
        sys.modules["extent_layout"] = SimpleNamespace(layout=None)
        trial = fixture.load("grouped_retained", HERE / "focused_serving.py")
        wrapper = fixture.load("grouped_launcher", HERE / "run.py")
        parent = h.read(here / "parent-result.json")
        golden = parent["arms"].pop("k8v5")
        parent["arms"]["q8"] = golden
        ready.update(decode_cache_bytes=128, full_kv_format="q8_group32_f16_scale", window_kv_format="q8_group32_f16_scale")
        golden["ready"] = ready
        golden["heads"] = {k: dict(v, control_top_probability=0.7 if k.endswith("-64") else 0.95)
                           for k, v in golden["heads"].items()}
        h.save(here / "parent-result.json", parent)
        build = dict(native_commit="test", binary_sha256=h.sha(here / "visit-retention.native"), parent_commit="test")
        h.save(here / "parent-build.json", build)
        h.save(here / "cache-build.json", dict(build, baseline_binary_sha256=build["binary_sha256"]))
        plan = h.read(projections / "projection-plan.json")
        h.save(here / "projection-plan.json", plan)
        six = plan["rules"] + [h.read(projections / "shape-coverage.json")["next_router_rule"]]
        residual = h.read(studies / "c4-q8-residual-projections/residual-plan.json")
        rules = {"six": six, "eight": six + residual["residual"]["added_rules"]}
        h.save(here / "residual-result.json", dict(common, rules=rules, quality={"eight":{"measured_quality_preserved":True}}))
        grades = dict(correct=3, hosted_correct=3, cases={"fixture": {"generated_ids": [5, 13]}})
        h.save(here / "pinned-result.json", dict(common, phase="complete", measured_quality_preserved=True,
               build=build, projection_rules=six, trial=dict(answer_grades=grades)))
        h.save(here / "q8-transfer-reference.json", dict(overlay={"fixture": True}))

        @contextmanager
        def layout(here, dest, *args):
            (dest / "runtime").mkdir()
            yield {}

        @contextmanager
        def native(cfg, loader, model, physical, price, dest, width, contexts):
            assert contexts == ready["session_contexts"] and (dest / "runtime/cache-format").read_text() == "q8"
            h.save(dest / "ready.json", dict(ready=ready))
            h.save(dest / "overlay-build.json", {"fixture": True})
            (dest / "trace-start.loaded").touch()
            yield pipe

        calls = dict.fromkeys(trial.MODES, 0)
        original = pipe.write

        def wire(raw):
            req = json.loads(raw)
            original(raw)
            if "decode_sessions" not in req:
                return
            assert len(req["decode_sessions"]) == 4 and req["expert_schedule"] == "visit_retained_wave"
            assert req["segmented_uploads"] is False
            mode = req["expert_wave_transfer"]
            assert mode in ("overlap_gather_grouped_retained", "overlap_gather_pinned_retained")
            grouped = mode == "overlap_gather_grouped_retained"
            arm = "joint" if req["joint_q8_attention"] else "grouped" if grouped else "six" if len(req["small_bf16_projections"]) == 6 else "eight"
            assert (arm in ("joint", "grouped")) == grouped
            selected = rules["six" if arm == "six" else "eight"]
            assert req["small_bf16_projections"] == [[r[k] for k in ("rows", "inputs", "outputs", "method")] for r in selected]
            c = pipe.reply["counters"]
            c.update(small_bf16_projections=trial.DISPATCH[arm][0], grouped_bf16_launches=48,
                     expert_cache_hits=12, expert_cache_misses=5, deferred_retained_bytes=2048,
                     pinned_retained_bytes=2048, pinned_retained_fills=4, pinned_retained_packs=2 if grouped else 4,
                     pinned_retained_prepare_ns=100, pinned_retained_wait_ns=50, joint_q8_layers=48 if arm == "joint" else 0)
            calls[arm] += 1

        def head(client, *_, **_kw):
            result = copy.deepcopy(heads)
            if client.client.arm == "joint":
                result["0-64"][0] += 0.2
            return result, []

        def grade(here, folder, model, protocol, client, sched, members, contexts):
            result = copy.deepcopy(grades)
            if client.client.arm == "joint":
                result["cases"]["fixture"]["generated_ids"].append(22)
            return result

        def capture(proc, dest, sched, clients, members, ids, recorded, *, arms, positions):
            assert proc is pipe and tuple(arms) == trial.MODES and positions == (34, 36)
            result = []
            for arm in arms:
                layers = 48 if arm == "joint" else 0
                for pos in positions:
                    counters = {key: 12 for key in trial.WORK}
                    counters.update(pinned_retained_packs=6 if arm in ("grouped", "joint") else 12, joint_q8_layers=layers)
                    counts = {"ink2g_attn_scores_kernel": (48-layers)*4, "ink2g_attn_fold_kernel": (48-layers)*4,
                              "ragged_q8_fold": layers, "ragged_q8_scores": layers, "ink2g_sgemm_bf16_kernel": 17 if arm == "six" else 0}
                    result.append(dict(arm=arm, position=pos, counters=counters, kernel_ms=65, idle_ms=25,
                        h2d_outside_kernels_ms=32, h2d_bytes=14000, input=[1], output=[2], starting_positions=[pos],
                        kernels_by_time=[dict(kernel=k, calls=n, milliseconds=n/10) for k,n in counts.items() if n]))
            return result

        http = fixture.load("grouped_http", HERE / "heldout_http.py")
        with (patch.object(sys.modules["host_budget_serving"], "heldout_http", http),
              patch.object(trial, "layout", layout), patch.object(trial, "load_mixed", native),
              patch.object(trial, "test_dma", return_value={"only_cpu_fixture":True}), patch.object(trial, "verified_grants"),
              patch.object(trial, "quality", head), patch.object(trial, "natural_grades", grade),
              patch.object(trial.transfer_trace, "prepare", return_value=({"verified":True}, {"fixture":"1"})),
              patch.object(trial.transfer_trace, "capture", capture),
              patch.object(trial.transfer_trace, "activity_report", lambda dest, windows: {"steps":windows}),
              patch.object(trial, "observe_workers", lambda *_: lambda run, payload: (run(payload), {"fixture":True})),
              patch.object(pipe, "write", wire)):
            trial.run(here, out, common, None, None, None, None, {"1024":{}}, sched, step, old, members)
        report = h.read(out / "c4-grouped-retained.json")
        wrapper.verify_result(report)
        assert calls == {"six":189, "eight":378, "grouped":378, "joint":189}, calls
        assert all(report["quality"][arm]["measured_quality_preserved"] for arm in ("six", "eight", "grouped"))
        q = report["quality"]["joint"]
        assert not q["measured_quality_preserved"] and q["exact_heads"] == 27
        assert q["exact_uncertain_heads"] == q["uncertain_heads"] - 1 and q["answer_grades"]["cases"] != grades["cases"]
        for bad in ("missing_round", "wrong_work", "untracked_pack", "false_joint", "wrong_gpu_bytes"):
            changed = copy.deepcopy(report)
            try:
                if bad == "missing_round":
                    changed["trials"]["eight"]["rounds"].pop()
                    wrapper.verify_result(changed)
                elif bad in ("wrong_work", "untracked_pack"):
                    key = "expert_upload_bytes" if bad == "wrong_work" else "pinned_retained_packs"
                    changed["trials"]["grouped"]["rounds"][1]["decode_profile"][-1]["counters"][key] = 0
                    trial.validate_rounds(changed["trials"]["grouped"], "eight", "grouped")
                else:
                    steps = changed["activity"]["steps"]
                    if bad == "false_joint":
                        steps[-1]["counters"]["joint_q8_layers"] = 0
                    else:
                        steps[4]["h2d_bytes"] += 512
                    trial.price_trace(changed["activity"])
            except AssertionError:
                continue
            raise AssertionError(f"accepted {bad}")
        h.save(output, dict(driver_sha256=h.sha(HERE / "focused_serving.py"), http_sha256=h.sha(HERE / "heldout_http.py"),
                launcher_sha256=h.sha(HERE / "run.py"), native_requests=calls, measured_full_width_grants=360,
                forced_heads_per_arm=28, negative_cases=5, captured_windows=8, rejected_changed_uncertain_head=True,
                rejected_changed_natural_answer=True, scope="Real four-client loopback Layby HTTP/SSE with simulated native records; the CUDA partial-DMA test runs separately on the sponsor."))

    fixture.exercise(short, bench, base, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
