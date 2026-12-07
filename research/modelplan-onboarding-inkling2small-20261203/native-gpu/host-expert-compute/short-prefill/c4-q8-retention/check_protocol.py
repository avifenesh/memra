"""Exercise projection selection, two retention schedules and Q8 reference parity on Linux CPU."""

from contextlib import contextmanager
import copy
import importlib.util
import json
import mmap
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def check(short, bench, base, shard, output):
    spec = importlib.util.spec_from_file_location("fixture", shard/"check_protocol.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    sys.path.insert(0, str(shard.resolve()))

    def extension(here, out, common, pipe, sched, step, old, members, heads, ready, _):
        helpers = sys.modules["serving_helpers"]
        host = sys.modules["host_budget_serving"]
        source = HERE.parent/"c4-decayed-retention"
        http = fixture.load("retention_http", source/"heldout_http.py")
        core = fixture.load("retention_trial", source/"focused_serving.py")
        sys.modules["retention_trial"] = core
        driver = fixture.load("q8_retention", HERE/"focused_serving.py")
        policy = helpers.read(here/"parent-result.json")
        reference = helpers.read(here/"serving-reference.json")
        helpers.save(here/"serving-reference.json", dict(reference,placement_sha256=policy["placement_sha256"]))
        golden = policy["arms"].pop("k8v5")
        ready.update(full_kv_format="q8_group32_f16_scale", window_kv_format="q8_group32_f16_scale")
        golden["ready"] = ready
        golden["answer_grades"] = dict(correct=3,cases={"fixture":{"correct":True,"generated_ids":[7,13]}})
        policy["arms"]["q8"] = golden
        helpers.save(here/"parent-result.json", policy)
        helpers.save(here/"cache-build.json", dict(native_commit="fixture",binary_sha256=helpers.sha(here/"visit-retention.native")))
        rules = helpers.read(HERE.parent/"c4-q5-fold-projections/projection-plan.json")["rules"]
        rules = rules + [helpers.read(HERE.parent/"c4-q5-fold-projections/shape-coverage.json")["next_router_rule"]]
        prior = dict(common, phase="complete",cache="q8",timed_arms=["default","six_shapes"],
                     quality={a:dict(measured_quality_preserved=True) for a in ("default","six_shapes")},
                     rules=dict(default=[],six_shapes=rules),overlay={"verified":"fixture"},
                     trial=dict(rounds=[dict(arm=a,continuation_aggregate_tok_s=s,late_dispatch_counts=[d])
                                        for a,s,d in (("default",9,(0,0)),("six_shapes",17,(384,48)),
                                                      ("six_shapes",16,(384,48)),("default",8,(0,0)))]))
        helpers.save(here/"q8-projection-result.json", prior)
        changed = copy.deepcopy(prior)
        changed["quality"]["six_shapes"]["measured_quality_preserved"] = False
        assert driver.select(changed)["arm"] == "default" and driver.select(prior)["arm"] == "six_shapes"

        @contextmanager
        def layout(here, dest, *_):
            (dest/"runtime").mkdir()
            yield {}

        @contextmanager
        def native(cfg, loader, model, physical, price, dest, width, contexts):
            assert (dest/"runtime/cache-format").read_text() == "q8" and contexts == ready["session_contexts"]
            folder = dest/"complete-expert-overlay"
            folder.mkdir()
            mapped = folder/"experts.safetensors"
            mapped.write_bytes(bytes(4096))
            helpers.save(dest/"overlay-build.json",prior["overlay"])
            helpers.save(dest/"ready.json", {"ready":ready})
            with mapped.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ):
                yield pipe

        original = pipe.write
        schedules = set()
        def wire(raw):
            request = json.loads(raw)
            original(raw)
            if "decode_sessions" in request:
                assert len(request["small_bf16_projections"]) == 6 and not request["segmented_uploads"]
                mode = request["expert_schedule"]
                schedules.add(mode)
                retained = 1000 if mode == "decayed_visit_retained_wave" else 2000
                pipe.reply["counters"].update(expert_upload_bytes=4096+retained, immediate_retained_h2d_bytes=retained,
                                              deferred_retained_bytes=0, small_bf16_projections=384, grouped_bf16_launches=48)

        def grades(here, dest, model, protocol, client, *args):
            answers = copy.deepcopy(golden["answer_grades"])
            if corrupt and client.mode == "decayed_visit_retained_wave":
                answers["cases"]["fixture"]["generated_ids"].append(99)
            return answers

        with (patch.dict(sys.modules, {"extent_layout":SimpleNamespace(layout=layout)}),
              patch.object(sys.modules["cache_control"], "natural_grades", grades),
              patch.object(host, "heldout_http", http), patch.object(helpers, "ROOT", here),
              patch.object(core, "load_mixed", native), patch.object(core, "verified_grants"),
              patch.object(core, "quality", lambda *a,**kw:(heads,[])),
              patch.object(core, "observe_workers", lambda *_: lambda f,x:(f(x),{"fixture":True})),
              patch.object(pipe, "write", wire)):
            for corrupt in (False,True):
                driver.run(here,out,common,None,None,None,None,{"1024":{}},sched,step,old,members)
                report = helpers.read(out/"c4-retention.json")
                assert report["phase"] == "complete" and report["quality_preserved"] == (not corrupt)
                assert report["exact_logits"] == 28 and report["paired_immediate_retained_reduction"] == [0.5,0.5]
                assert all(len(r["late_steps"]) == 30 and r["late_cpu"]["complete"] for r in report["rounds"])
            assert schedules == {"visit_retained_wave","decayed_visit_retained_wave"}
            case = next(m for m in members if m["case"] in golden["rounds"][0]["generated_ids"])
            contexts = helpers.read(here/"armed.json")["session_contexts"]
            cases = helpers.read(here/"armed.json")["cases"]
            panel = [dict(next(m for m in members if m["case"]==name),context=n) for name,n in zip(cases,contexts,strict=True)]
            client = core.Admission(old.Options(pipe,64,"overlap_gather",True,0),"visit_retained_wave",projection_rules=rules)
            core.cold_start(sched,pipe,panel[0]["tokens"][0])
            load = next(out.glob("model-*"))
            host.http_burst(here,load/"solo-check",dict(arm="default",profile_gather=True),sched,client,step,panel,
                            golden["rounds"][0]["generated_ids"],1024,64,solo_case=case["case"])
            phases = fixture.load("burst_phases", short/"retained-transfer/divergence/native-visits/native-homes/backed-slots/burst_phases.py")
            identity = dict(observed_job="fixture",sampler_job="fixture",package_sha256="fixture")
            header = dict(job="fixture",package="fixture",ticks_per_s=100,kind="start")
            with patch.object(phases,"observations",return_value=[header]):
                combined = phases.focused(out,identity,c4=True)["bursts"]
            assert len(combined) == 13
            assert all(("late_c1_tokens_34_to_64" if tag.endswith("/solo-check") else "late_c4_tokens_34_to_64")
                       in burst["windows"] for tag,burst in combined.items())
        helpers.save(output,dict(driver_sha256=helpers.sha(HERE/"focused_serving.py"),
            core_sha256=helpers.sha(source/"focused_serving.py"), exercised_http=12, checked_late_steps=240,
            quality_ineligible_fast_arm_rejected=True, natural_answer_change_detected=True, exact_logits=28,
            immediate_fill_change_detected=True, one_and_four_user_sampler_windows_verified=True,
            scope="Loopback Layby with native events simulated on Linux CPU."))
    fixture.exercise(short, bench, base, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
