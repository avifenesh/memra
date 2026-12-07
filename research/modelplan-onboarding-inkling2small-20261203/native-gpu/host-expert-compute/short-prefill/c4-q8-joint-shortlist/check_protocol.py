"""Exercise all three paired crossovers through the four-client Layby loopback fixture."""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def check(inputs, bench, base, out_path):
    shard = base/"c4-shard-backing"
    projections = base/"c4-q5-fold-projections"
    retained = base/"c4-deferred-retained"
    sys.path[:0] = list(map(str, (projections, shard, retained, retained/"cupti", base/"kv-c4-k8v5", base)))
    spec = importlib.util.spec_from_file_location("serving_fixture", shard/"check_protocol.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    def exercise(here, output, common, pipe, scheduler, step, old, members, heads, ready, _):
        h = sys.modules["serving_helpers"]
        sys.modules["extent_layout"] = SimpleNamespace(layout=None)
        fixture.load("pinned_trial", base/"c4-q8-pinned-retained/focused_serving.py")
        trial = fixture.load("combined_trial", HERE/"focused_serving.py")
        wrapper = fixture.load("combined_runner", HERE/"run.py")
        plan = h.read(projections/"projection-plan.json")
        h.save(here/"projection-plan.json", plan)
        rules = h.read(HERE/"eight-projections.json")["rules"]
        build = dict(native_commit="candidate", parent_commit="joint-parent", binary_sha256=h.sha(here/"visit-retention.native"))
        h.save(here/"cache-build.json", build)
        parent = h.read(here/"parent-result.json")
        gold = parent["arms"].pop("k8v5")
        parent["arms"]["q8"] = gold
        ready.update(decode_cache_bytes=128, full_kv_format="q8_group32_f16_scale", window_kv_format="q8_group32_f16_scale")
        grades = dict(correct=3, hosted_correct=3, cases={"fixture": {"generated_ids":[5,13]}})
        gold.update(ready=ready, answer_grades=grades)
        for key, value in gold["heads"].items():
            value["control_top_probability"] = .7 if key.endswith("-64") else .95
        h.save(here/"parent-result.json", parent)
        h.save(here/"joint-result.json", dict(common, phase="complete", quality={"joint":{"measured_quality_preserved":True}},
                                             projection_rules=rules, build=dict(native_commit="joint-parent")))
        h.save(here/"solo-shortlist.json", dict(common, phase="complete", quality={"measured_quality_preserved":True}))
        h.save(here/"eight-projections.json", dict(common, phase="complete", quality={"eight":{"measured_quality_preserved":True}},
                                                  rules=rules, overlay={"fixture":True}))
        h.save(here/"decay-result.json", dict(common, phase="complete", quality_preserved=True, projection_rules=rules["six"]))

        @contextmanager
        def layout(here, dest, *args):
            (dest/"runtime").mkdir()
            yield {}

        @contextmanager
        def native(cfg, loader, model, physical, price, dest, width, contexts):
            assert contexts == ready["session_contexts"] and (dest/"runtime/cache-format").read_text() == "q8"
            h.save(dest/"ready.json", dict(ready=ready))
            h.save(dest/"overlay-build.json", {"fixture":True})
            (dest/"trace-start.loaded").touch()
            yield pipe

        calls = dict.fromkeys(trial.ARMS, 0)
        original = pipe.write
        def wire(line):
            req = json.loads(line)
            original(line)
            if not req.get("decode_sessions"):
                return
            dispatch = req["small_bf16_projections"]
            decayed = req["expert_schedule"] == "decayed_visit_retained_wave"
            arm = trial.ARMS[2 if decayed else int(req["router_shortlist"])]
            assert not decayed or req["router_shortlist"]
            expected = rules["eight"]
            assert dispatch == [[r[k] for k in ("rows","inputs","outputs","method")] for r in expected]
            assert len(req["decode_sessions"]) == 4 and req["segmented_uploads"] is False
            assert req["expert_wave_transfer"] == "overlap_gather_grouped_retained" and req["joint_q8_attention"] is True
            assert decayed or req["expert_schedule"] == "visit_retained_wave"
            size = 1024 if decayed else 2048
            pipe.reply["counters"].update(small_bf16_projections=trial.EXPECTED[arm][0], grouped_bf16_launches=48,
                expert_cache_hits=12, expert_cache_misses=5, deferred_retained_bytes=size, pinned_retained_bytes=size,
                joint_q8_layers=48,pinned_retained_fills=6,pinned_retained_packs=3,expert_upload_calls=13)
            calls[arm] += 1

        def head(client, *args, **kwargs):
            result = deepcopy(heads)
            if client.mode == "decayed_visit_retained_wave":
                result["0-64"][0] += 0.2
            return result, []

        def grade(here, folder, model, protocol, client, sched, members, contexts):
            result = deepcopy(grades)
            if client.mode == "decayed_visit_retained_wave":
                result["cases"]["fixture"]["generated_ids"].append(22)
            return result

        def capture(*args, arms, positions):
            assert tuple(arms) == trial.ARMS and positions == (34,36)
            def mark(arm,p):
                route="ink2g_route_kernel(" if arm==arms[0] else "inkling_router_topk<128>"
                kernels=[dict(kernel=name,calls=48,milliseconds=1.) for name in (route,"ragged_q8_scores","ragged_q8_fold")]
                return dict(arm=arm,position=p,kernels_by_time=kernels,counters=dict(joint_q8_layers=48,expert_upload_bytes=100),
                            input=[p],output=[p+1],starting_positions=[p]*4,wall_ms=10,kernel_ms=4,idle_ms=2,h2d_outside_kernels_ms=4)
            return [mark(arm,p) for arm in arms for p in positions]

        http_path = base/"c4-q8-grouped-retained/heldout_http.py"
        http = fixture.load("combined_http", http_path)
        with (patch.object(sys.modules["host_budget_serving"],"heldout_http",http),
              patch.object(trial,"layout",layout), patch.object(trial,"load_mixed",native),
              patch.object(trial,"quality",head), patch.object(trial,"natural_grades",grade), patch.object(trial,"verified_grants"),
              patch.object(trial,"observe_workers",lambda *_: lambda fn,p: (fn(p),{"fixture":True})),
              patch.object(trial.transfer_trace,"prepare",return_value=({"verified":True},{"fixture":"1"})),
              patch.object(trial.transfer_trace,"capture",capture),
              patch.object(trial.transfer_trace,"activity_report",lambda dest, windows: {"steps":windows}), patch.object(pipe,"write",wire)):
            trial.run(here, output, common, None, None, None, None, {"1024":{}}, scheduler, step, old, members)
        report = h.read(output/"c4-joint-shortlist.json")
        wrapper.verify_result(report)
        assert list(calls.values()) == [378,378,378], calls
        assert all(report["quality"][a]["measured_quality_preserved"] for a in trial.ARMS[:2])
        q = report["quality"][trial.ARMS[2]]
        assert not q["measured_quality_preserved"] and q["exact_uncertain"] == q["uncertain"]-1 and q["answer_grades"] != grades
        for mistake in ("missing_window","missing_round","dropped_pack","unmatched_work","wrong_router","missing_joint"):
            broken = deepcopy(report)
            a,b = trial.PAIRS[0]
            pair = broken["trials"][f"{a}-to-{b}"]
            try:
                if mistake == "missing_window":
                    broken["activity"]["steps"].pop()
                    wrapper.verify_result(broken)
                elif mistake == "missing_round":
                    pair["rounds"].pop()
                    wrapper.verify_result(broken)
                elif mistake in ("wrong_router","missing_joint"):
                    mark=broken["activity"]["steps"][2]
                    if mistake=="wrong_router":
                        mark["kernels_by_time"][0]["kernel"]="ink2g_route_kernel("
                    else:
                        mark["counters"]["joint_q8_layers"]=47
                    trial.price_activity(broken["activity"])
                else:
                    key = "pinned_retained_bytes" if mistake == "dropped_pack" else "expert_upload_bytes"
                    for record in pair["rounds"][1]["decode_profile"][-30:]:
                        record["counters"][key] = 0
                    trial.validate_steps(pair,(a,b))
            except AssertionError:
                continue
            raise AssertionError(f"accepted {mistake}")
        h.save(out_path,dict(driver_sha256=h.sha(HERE/"focused_serving.py"), launcher_sha256=h.sha(HERE/"run.py"),
            test_sha256=h.sha(HERE/"check_protocol.py"), http_sha256=h.sha(http_path), requests_per_arm=calls, causal_contrasts=len(trial.PAIRS),
            late_four_user_steps=360, simulated_trace_marks=6, evidence_rejections=6, changed_weak_head_rejected=True,
            changed_answer_path_rejected=True, scope="Layby loopback HTTP on Linux CPU with simulated native events."))

    fixture.exercise(inputs, bench, base, out_path, extension=exercise)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
