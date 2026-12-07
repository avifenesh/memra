"""Exercise four simultaneous Layby clients and verify selector evidence on the CPU."""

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
    root = HERE.parent
    retained = root / "c4-deferred-retained"
    study = root / "c4-q5-fold-projections"
    sys.path[:0] = list(map(str, (study, shard, retained, retained / "cupti", root / "kv-c4-k8v5", base)))
    spec = importlib.util.spec_from_file_location("fixture", shard / "check_protocol.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    def extension(here, out, common, pipe, sched, step, old, members, heads, ready, _):
        h = sys.modules["serving_helpers"]
        sys.modules["extent_layout"] = SimpleNamespace(layout=None)
        trial = fixture.load("joint_products", HERE / "focused_serving.py")
        wrapper = fixture.load("product_launcher", HERE / "run.py")
        parent = h.read(here / "parent-result.json")
        base = parent["arms"].pop("k8v5")
        parent["arms"]["q8"] = base
        build = dict(binary_sha256=h.sha(here / "visit-retention.native"), native_commit="fixture")
        ready.update(decode_cache_bytes=128, full_kv_format="q8_group32_f16_scale", window_kv_format="q8_group32_f16_scale")
        base["ready"] = ready
        base["heads"] = {k: dict(v, control_top_probability=0.6 if k.endswith("-64") else 0.95)
                         for k, v in base["heads"].items()}
        h.save(here / "parent-result.json", parent)
        h.save(here / "cache-build.json", dict(build, baseline_binary_sha256=build["binary_sha256"], parent_commit="fixture"))
        plan = h.read(study / "projection-plan.json")
        h.save(here / "projection-plan.json", plan)
        rules = plan["rules"] + [h.read(study / "shape-coverage.json")["next_router_rule"]]
        grades = dict(correct=3, hosted_correct=3, cases={"fixture": {"generated_ids": [5, 13]}})
        prior = dict(common, phase="complete", measured_quality_preserved=True, build=build,
                     projection_rules=rules, trial=dict(answer_grades=grades))
        h.save(here / "pinned-result.json", prior)
        h.save(here / "q8-transfer-reference.json", dict(overlay={"fixture": True}))
        calls = dict.fromkeys(trial.MODES, 0)
        arms = {v: k for k, v in trial.MODES.items()}

        @contextmanager
        def layout(here, dest, *args):
            (dest / "runtime").mkdir()
            yield {}

        @contextmanager
        def native(cfg, loader, model, physical, price, dest, width, contexts):
            assert (dest / "runtime/cache-format").read_text() == "q8" and contexts == ready["session_contexts"]
            h.save(dest / "ready.json", dict(ready=ready))
            h.save(dest / "overlay-build.json", {"fixture": True})
            (dest / "trace-start.loaded").touch()
            yield pipe

        original_wire = pipe.write

        def wire(raw):
            request = json.loads(raw)
            original_wire(raw)
            if "decode_sessions" not in request:
                return
            mode = (request["grouped_expert_products"], request["mapped_gate_up"])
            calls[arms[mode]] += 1
            assert len(request["decode_sessions"]) == 4 and len(request["small_bf16_projections"]) == 6
            assert request["expert_wave_transfer"] == "overlap_gather_pinned_retained"
            assert request["expert_schedule"] == "visit_retained_wave" and request["segmented_uploads"] is False
            c = pipe.reply["counters"]
            c.update(small_bf16_projections=384, grouped_bf16_launches=48, expert_cache_hits=12, expert_cache_misses=4,
                     deferred_retained_bytes=2048, pinned_retained_bytes=2048, pinned_retained_fills=2)
            if mode[0]:
                c.update(routed_product_groups=5, routed_product_pairs=8)
            if mode[1]:
                c.update(mapped_gate_up_tiles=3)

        def candidate_heads(client, *_args, **_kw):
            current = copy.deepcopy(heads)
            if client.client.arm == "both":
                current["0-64"][0] += 0.25
            return current, []

        def candidate_grades(here, folder, model, protocol, client, sched, members, contexts):
            answer = copy.deepcopy(grades)
            if client.client.arm == "both":
                answer["cases"]["fixture"]["generated_ids"].append(8)
            return answer

        def capture(proc, dest, sched, clients, members, ids, recorded, *, arms, positions):
            assert proc is pipe and tuple(arms) == tuple(trial.MODES) and positions == (34, 36)
            result = []
            lines = []
            for arm in arms:
                grouped, fused = trial.MODES[arm]
                for position in positions:
                    c = {k: 100 for k in trial.WORK}
                    src = "routed_group_product<true>" if grouped else "selected_product<false,true>"
                    kernels = [dict(kernel=src, calls=3 if fused else 9, milliseconds=5),
                               dict(kernel="ink2g_swiglu_kernel<true>", calls=3, milliseconds=1)]
                    if grouped:
                        c.update(routed_product_groups=5, routed_product_pairs=8)
                    if fused:
                        c["mapped_gate_up_tiles"] = 3
                        symbol = "routed_gate_up_product<true>" if grouped else "selected_product<true,true>"
                        kernels.append(dict(kernel=symbol, calls=3, milliseconds=3))
                    start = len(result) * 100_000_000 + 1
                    clock = start
                    for row in kernels:
                        if "product<" not in row["kernel"]:
                            continue
                        count = row["calls"]
                        total = int(row["milliseconds"]*1e6)
                        dual = "gate_up" in row["kernel"] or row["kernel"].startswith("selected_product<true")
                        for i in range(count):
                            end = clock + total // count + int(i < total % count)
                            lines.append(f"{clock}\t{end}\t288\t4\t{2 if dual else 1}\t256\t1\t1\t32\t512\t0\t{row['kernel']}")
                            clock = end
                    result.append(dict(arm=arm, position=position, counters=c, kernels_by_time=kernels, start_ns=start, end_ns=clock+1,
                                       wall_ms=15, kernel_ms=9, input=[1], output=[2], starting_positions=[position]))
            (dest / "product-shapes.tsv").write_text("\n".join([*lines, "# end\tdropped=0\tmalformed=0", ""]))
            return result

        host = sys.modules["host_budget_serving"]
        http = fixture.load("product_http", HERE / "heldout_http.py")
        with (patch.object(host, "heldout_http", http), patch.object(trial, "layout", layout),
              patch.object(trial, "load_mixed", native), patch.object(trial, "verified_grants"),
              patch.object(trial, "quality", candidate_heads), patch.object(trial, "natural_grades", candidate_grades),
              patch.object(trial.transfer_trace, "prepare", return_value=({"verified": True}, {"fixture": "1"})),
              patch.object(trial.transfer_trace, "capture", capture),
              patch.object(trial.transfer_trace, "activity_report", lambda dest, ws: {"steps": ws}),
              patch.object(trial, "observe_workers", lambda *_: lambda f, x: (f(x), {"fixture": True})),
              patch.object(pipe, "write", wire)):
            trial.run(here, out, common, None, None, None, None, {"1024": {}}, sched, step, old, members)
        r = h.read(out / "c4-products.json")
        wrapper.verify_result(r)
        assert len(r["product_shapes"]) == 8
        assert all(r["quality"][a]["measured_quality_preserved"] for a in ("separate", "fused", "grouped"))
        assert not r["quality"]["both"]["measured_quality_preserved"] and r["quality"]["both"]["exact_heads"] == 27
        assert r["quality"]["both"]["exact_uncertain_heads"] == r["quality"]["both"]["uncertain_heads"] - 1
        assert r["quality"]["both"]["answer_grades"]["cases"] != grades["cases"]
        assert calls == {"separate":378, "fused":189, "grouped":378, "both":189}, calls
        diverged = copy.deepcopy(r["trials"]["fused"])
        diverged["rounds"][1]["generated_ids"][next(iter(diverged["rounds"][1]["generated_ids"]))][40] += 1
        from grant_profiles import paired
        diverged["pairs"][0] = paired(*diverged["rounds"][:2])
        assert diverged["pairs"][0]["wholly_matched_prefix_tokens"] == 40
        for step, row in zip(diverged["pairs"][0]["steps"], diverged["rounds"][1]["decode_profile"][-30:], strict=True):
            if step["output_token"] >= 42:
                row["counters"]["expert_upload_bytes"] += 1
        trial.validate_rounds(diverged, "separate", "fused")
        for spec in ("missing_burst", "wrong_work", "missing_fusion", "wrong_kernel", "wrong_gpu_time"):
            changed = copy.deepcopy(r)
            try:
                if spec == "missing_burst":
                    changed["trials"]["fused"]["rounds"].pop()
                    wrapper.verify_result(changed)
                elif spec == "wrong_kernel":
                    changed["activity"]["steps"][-1]["kernels_by_time"][-1]["calls"] = 2
                    trial.price_trace(changed["activity"])
                elif spec == "wrong_gpu_time":
                    changed["activity"]["steps"][0]["kernels_by_time"][0]["milliseconds"] += 0.125
                    trial.product_shapes(changed["activity"], out / r["directory"] / "product-shapes.tsv")
                else:
                    counter = "expert_upload_bytes" if spec == "wrong_work" else "mapped_gate_up_tiles"
                    for row in changed["trials"]["fused"]["rounds"][1]["decode_profile"][-30:]:
                        row["counters"][counter] = 0
                    trial.validate_rounds(changed["trials"]["fused"], "separate", "fused")
            except AssertionError:
                continue
            raise AssertionError(f"accepted {spec}")
        h.save(output, dict(driver_sha256=h.sha(HERE / "focused_serving.py"), http_sha256=h.sha(HERE / "heldout_http.py"),
                            launcher_sha256=h.sha(HERE / "run.py"), native_decode_requests=calls, full_width_late_grants=360,
                            forced_heads_per_arm=28, gpu_markers=8, rejected_changed_low_confidence_head=True,
                            rejected_changed_natural_answer=True, preserved_divergent_serving_evidence=True,
                            negative_cases=5, shape_windows=8,
                            scope="Real four-client loopback HTTP/SSE with synthetic native outputs and GPU activity."))

    fixture.exercise(short, bench, base, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
