"""Check the actual four-user HTTP path and both native wire policies on a Linux CPU fixture."""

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
    retained = root/"c4-deferred-retained"
    sys.path[:0] = list(map(str,(root/"c4-q5-fold-projections",shard,retained,retained/"cupti",root/"kv-c4-k8v5",base)))
    spec = importlib.util.spec_from_file_location("fixture",shard/"check_protocol.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    def extension(here,out,common,pipe,sched,step,old,members,heads,ready,_):
        h = sys.modules["serving_helpers"]
        sys.modules["extent_layout"] = SimpleNamespace(layout=None)
        trial = fixture.load("fixed_transfer",HERE/"focused_serving.py")
        parent = h.read(here/"parent-result.json")
        baseline = parent["arms"].pop("k8v5")
        parent["arms"]["q8"] = baseline
        build = dict(binary_sha256=h.sha(here/"visit-retention.native"),native_commit="fixture")
        parent["build"] = build
        ready.update(decode_cache_bytes=128,full_kv_format="q8_group32_f16_scale",window_kv_format="q8_group32_f16_scale")
        baseline["ready"]=ready
        h.save(here/"parent-result.json",parent)
        h.save(here/"cache-build.json",dict(build,baseline_binary_sha256=build["binary_sha256"],parent_commit="fixture"))
        store = root/"c4-q5-fold-projections"
        plan = h.read(store/"projection-plan.json")
        h.save(here/"projection-plan.json",plan)
        rules = plan["rules"]+[h.read(store/"shape-coverage.json")["next_router_rule"]]
        grades = dict(correct=3,cases={"fixture":{"generated_ids":[5,13]}})
        prior = dict(common,phase="complete",cache="q8",build=build,
            parent_report_sha256=h.sha(here/"parent-result.json"),
            quality={"six_shapes":dict(measured_quality_preserved=True,answer_grades=grades)},
            rules={"six_shapes":rules},overlay={"fixture":True})
        h.save(here/"q8-transfer-reference.json",prior)
        @contextmanager
        def layout(here,dest,*args):
            (dest/"runtime").mkdir()
            yield {}
        @contextmanager
        def native(cfg,loader,model,physical,price,dest,width,contexts):
            assert (dest/"runtime/cache-format").read_text()=="q8" and contexts==ready["session_contexts"]
            h.save(dest/"ready.json",dict(ready=ready))
            h.save(dest/"overlay-build.json",prior["overlay"])
            yield pipe
        host = sys.modules["host_budget_serving"]
        http = fixture.load("transfer_http",HERE/"heldout_http.py")
        wire = pipe.write
        calls = dict.fromkeys(trial.MODES.values(),0)
        def observe(raw):
            request=json.loads(raw)
            wire(raw)
            if "decode_sessions" in request:
                assert len(request["small_bf16_projections"])==6 and len(request["decode_sessions"])==4
                assert request["expert_schedule"]=="visit_retained_wave" and not request["segmented_uploads"]
                mode=request["expert_wave_transfer"]
                calls[mode]+=1
                pipe.reply["counters"].update(small_bf16_projections=384,grouped_bf16_launches=48,
                    deferred_retained_bytes=2048,expert_cache_hits=12,expert_cache_misses=4)
                if mode==trial.MODES["pinned"]:
                    pipe.reply["counters"].update(pinned_retained_bytes=2048,pinned_retained_fills=2,
                        pinned_retained_prepare_ns=300,pinned_retained_wait_ns=80)
        with (patch.object(host,"heldout_http",http),patch.object(trial,"layout",layout),
              patch.object(trial,"load_mixed",native),patch.object(trial,"verified_grants"),
              patch.object(trial,"natural_grades",return_value=grades),patch.object(trial,"quality",return_value=(heads,[])),
              patch.object(trial.transfer_trace,"prepare",return_value=({"verified":False},{})),
              patch.object(trial,"observe_workers",lambda *_:lambda f,x:(f(x),{"fixture":True})),
              patch.object(pipe,"write",observe)):
            trial.run(here,out,common,None,None,None,None,{"1024":{}},sched,step,old,members)
        result=h.read(out/"c4-transfer.json")
        assert result["phase"]=="complete" and result["measured_quality_preserved"]
        assert set(calls.values())=={189}
        for kind in ("pinned_missing","control_packed","dispatch_lost","changed_weight_bytes","excess_pinned_bytes"):
            modified=copy.deepcopy(result["trial"])
            row=modified["rounds"][0 if kind=="control_packed" else 1]
            if kind=="dispatch_lost":
                row["late_dispatch_counts"]=[[336,48]]
            elif kind=="changed_weight_bytes":
                row["decode_profile"][-1]["counters"]["expert_upload_bytes"]+=16
            elif kind=="excess_pinned_bytes":
                row["decode_profile"][-1]["counters"]["pinned_retained_bytes"]=2049
            else:
                row["decode_profile"][-1]["counters"]["pinned_retained_bytes"]=int(kind=="control_packed")
            try:
                trial.verify_rounds(modified)
            except AssertionError:
                continue
            raise AssertionError(f"invalid serving path accepted: {kind}")
        h.save(output,dict(driver_sha256=h.sha(HERE/"focused_serving.py"),heldout_http_sha256=h.sha(HERE/"heldout_http.py"),
            native_wire_calls=calls,negative_cases=5,quality_heads=28,late_full_width_grants=120,
            source="Real Layby HTTP/SSE on CPU with fixture model replies and CPU sampling."))
    fixture.exercise(short,bench,base,output,extension=extension)


if __name__ == "__main__":
    check(*map(Path,sys.argv[1:]))
