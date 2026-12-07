"""Exercise singleton Layby traffic, both wire settings, numerical checks and marker pairing on CPU."""

from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


def check(short, bench, base, shard, output, router=None):
    retained=HERE.parent/"c4-deferred-retained"
    sys.path[:0]=list(map(str,(shard,retained,retained/"cupti",HERE.parent/"kv-c4-k8v5",base)))
    spec=importlib.util.spec_from_file_location("solo_fixture",shard/"check_protocol.py")
    fixture=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    def extension(here,out,common,pipe,sched,old_step,old,panel,_,ready,unused):
        h=sys.modules["serving_helpers"]
        sys.modules["extent_layout"]=SimpleNamespace(layout=None)
        scaling=fixture.load("scaling",HERE.parent/"c4-q8-scaling/focused_serving.py")
        solo=fixture.load("solo_upload_trial",HERE/"focused_serving.py")
        directory=router if router else HERE
        trial=fixture.load("solo_router",router/"focused_serving.py") if router else solo
        protocol=h.read(here/"armed.json")
        cases=protocol["cases"]
        members=[dict(next(m for m in panel if m["case"]==k),context=c)
                 for k,c in zip(cases,protocol["session_contexts"],strict=True)]
        width=protocol["workspace_rows"]
        wire=pipe.write
        calls={False:0,True:0}
        positions_by_case={len(m["tokens"]):i+1 for i,m in enumerate(members)}
        active={}
        def logits(slot):
            result=[0.0]*200058
            result[slot]=1.0
            return result
        def handle(raw):
            request=json.loads(raw)
            if request.get("append"):
                assert request["stream"] is False and len(request["tokens"])==request["max_tokens"]==1
                segmented=request["segmented_uploads"]
                mode=request.get("router_shortlist",False) if router else segmented
                if router:
                    assert segmented is False
                calls[mode]+=1
                slot=request["session"]
                before=pipe.positions[slot]
                pipe.positions[slot]+=1
                misses=active[slot]
                selected=active[slot]-1
                pipe.reply=dict(event="done",tokens=[selected],starting_position=before,prompt_tokens=1,
                    expert_upload_bytes=misses*12582912,expert_upload_calls=misses*(2 if segmented else 9),
                    expert_cache_misses=misses,expert_cache_hits=384-misses,kernel_launches=1461,
                    router_host_round_trips=48)
                if request.get("last_logits"):
                    pipe.reply["last_logits"]=logits(selected)
            else:
                wire(raw)
                for slot,pos,tokens,emit in request.get("prefill_sessions",[]):
                    assert pos==0
                    active[slot]=positions_by_case.get(len(tokens),1)
                    if request.get("logits"):
                        pipe.reply["logits"]=logits(pipe.reply["tokens"][0])
        def step(client,slot,ids,do_append,emit):
            assert do_append and emit
            result=solo.append(sched,client,slot,ids[0])
            return result["tokens"],None,result
        def grade(here, folder, model, protocol, client, adapter, members, contexts):
            assert len(contexts)==1
            answers={}
            for m in members:
                adapter.reset(client,0)
                first=adapter.prefill(client,[[0,0,m["tokens"],True]])
                after=adapter.event(client,decode_sessions=[[0,first["tokens"][0]]],segmented_uploads=False)
                assert after["event"]=="decoded_sessions"
                answers[m["case"]]=dict(generated_ids=[first["tokens"][0],*after["tokens"]])
            return dict(cases=answers,correct=3,hosted_correct=3)
        @contextmanager
        def layout(here,dest,*args):
            (dest/"runtime").mkdir()
            yield {}
        @contextmanager
        def native(cfg,loader,model,physical,price,dest,w,contexts):
            assert w==width and (dest/"runtime/cache-format").read_text()=="q8"
            h.save(dest/"ready.json",dict(ready=dict(ready,full_kv_format="q8_group32_f16_scale",
                                                     window_kv_format="q8_group32_f16_scale")))
            h.save(dest/"overlay-build.json",{"checked":True})
            (dest/"trace-start.loaded").touch()
            yield pipe
        marks=[]
        def mark(proc,path,number,fn):
            assert proc is pipe and number==len(marks)+1
            marks.append(number)
            return fn(),dict(start_ns=number*100,end_ns=number*100+50)
        def activities(dest,windows):
            return dict(steps=[dict(w,h2d_calls=w["counters"]["expert_upload_calls"]+49,
                h2d_bytes=w["counters"]["expert_upload_bytes"]+64,h2d_by_stream_and_source=[],h2d_ms=2,
                wall_ms=10,kernel_ms=5,idle_ms=3,kernels_by_time=[dict(
                    kernel="inkling_router_topk<128>" if w["arm"]=="shortlist" else "ink2g_route_kernel(",
                    calls=48, milliseconds=1 if w["arm"]=="shortlist" else 4)]) for w in windows])
        host=sys.modules["host_budget_serving"]
        with (patch.object(host,"heldout_http",sys.modules["heldout_http"]),patch.object(h,"ROOT",here),
              patch.object(pipe,"write",handle),patch.object(trial,"layout",layout),patch.object(scaling,"load_mixed",native),
              patch.object(trial,"natural_grades",grade),
              patch.object(trial.transfer_trace,"prepare",return_value=({"verified":True},{"fixture":"1"})),
              patch.object(trial.transfer_trace.timing,"activate",lambda *_:None),
              patch.object(trial.transfer_trace,"mark",mark),patch.object(trial.transfer_trace,"activity_report",activities)):
            control=solo.Admission(old.Options(pipe,64,"overlap_gather",True,0),"visit_retained_wave",segmented_uploads=False)
            refs=[]
            for m in members:
                case=m["case"]
                scaling.reset(sched,pipe,members[0]["tokens"][0])
                refs.append(scaling.solo_burst(here,out/case,sched,control,step,members,{case:[cases.index(case)]*64},width,case))
            parent=h.read(here/"parent-result.json")
            h.save(here/"solo-reference.json",dict(parent_report_sha256=h.sha(here/"parent-result.json"),
                phase="complete",cache="q8",gpu=common["gpu"],checkpoint=common["checkpoint"],solo=refs,
                build=dict(binary_sha256=h.sha(here/"visit-retention.native")),overlay={"checked":True}))
            if router:
                binary=h.sha(here/"visit-retention.native")
                h.save(here/"cache-build.json",dict(binary_sha256=binary,baseline_binary_sha256=binary))
            calls[False]=0
            trial.run(here,out,common,None,None,None,None,{str(width):{}},sched,step,old,members)
        report=h.read(out/"c1-trace.json")
        assert report["phase"]=="complete" and report["quality"]["measured_quality_preserved"]
        assert report["quality"]["uncertain_heads"]==len(report["quality"]["heads"])==28
        assert len(report["archived_control_checks"])==8 and all(r.get("same_copy_counts",r["late_upload_calls"][0]==r["late_upload_calls"][1]) and r["same_ids"] and not r["changed_work"]
                                                              for r in report["archived_control_checks"])
        sample={"uncertain":solo.np.asarray([0.0,0.2,0.1],dtype="<f4")}
        changed={"uncertain":sample["uncertain"].copy()}
        changed["uncertain"][0]+=0.125
        score=trial.quality_result if router else solo.score_quality
        negative=score([sample,changed],report["quality"]["grades"],report["rounds"])
        assert not negative["measured_quality_preserved"] and negative["exact_uncertain_heads"]==0 and negative["uncertain_heads"]==1
        assert len(report["activity"]["steps"])==len(marks)==8
        assert len(report["matched_pairs"])==8 and calls[False]==calls[True]>0
        for x in report["matched_pairs"]:
            a,b=x["late_upload_calls"]
            assert x["same_ids"] and not x["changed_work"] and (a==b if router else a*2==b*9)
        first=report["rounds"][0]["cases"][0]
        second=copy.deepcopy(report["rounds"][1]["cases"][0])
        second["steps"][38]["counts"]["expert_upload_bytes"]+=16
        assert solo.paired(first,second)["changed_work"]==[dict(output_position=40,fields=["expert_upload_bytes"])]
        altered=copy.deepcopy(report["activity"])
        altered["steps"][-1]["starting_positions"][0]+=1
        analyze=trial.router_times if router else solo.price
        try:
            analyze(altered)
        except AssertionError:
            pass
        else:
            raise AssertionError("accepted a mismatched CUDA marker")
        if router:
            assert all(r["router_saved_ms"]==3 and r["same_expert_work"] for r in report["router_comparison"])
            wrong_kernel=copy.deepcopy(report["activity"])
            wrong_kernel["steps"][-1]["kernels_by_time"][0]["calls"]-=1
            try:
                analyze(wrong_kernel)
            except AssertionError:
                pass
            else:
                raise AssertionError("accepted the wrong shortlist launch count")
        h.save(output,dict(driver_sha256=h.sha(directory/"focused_serving.py"),scaling_driver_sha256=h.sha(HERE.parent/"c4-q8-scaling/focused_serving.py"),
                           rejected_wrong_selector=bool(router),shared_solo_driver_sha256=h.sha(HERE/"focused_serving.py"),
                           matched_gpu_markers=len(marks),changed_work_detected=True,replayed_sessions=16,
                           timed_late_tokens=480,forced_heads=28,full_vocabulary=200058,native_append_calls=calls,
                           scope="Real four-history solo HTTP/SSE through Layby; native replies, logits, grades and CUDA intervals are fixtures."))
    fixture.exercise(short,bench,base,output,extension=extension)


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
