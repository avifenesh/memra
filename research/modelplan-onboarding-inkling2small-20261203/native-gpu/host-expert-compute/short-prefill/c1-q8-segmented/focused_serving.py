"""Measure two-range expert uploads through the normal singleton Layby append path."""

from pathlib import Path
from statistics import median
import time

import numpy as np
import scaling
import transfer_trace
from cache_control import POSITIONS, natural_grades
from extent_layout import layout
from quality_helpers import differences
from serving_helpers import read, save, sha
from visit_serving import Admission


ARMS = ("fields", "segments")
WORK = ("expert_upload_bytes", "expert_cache_misses", "expert_cache_hits", "kernel_launches", "router_host_round_trips")
MARKERS = (34, 60)


def append(sched, client, slot, token, logits=False):
    result = sched.event(client, session=slot, tokens=[token], append=True, max_tokens=1,
                         last_logits=logits, ignore_eos=True, stream=False)
    assert result["event"] == "done" and len(result["tokens"]) == 1
    return result


class SoloAnswers:
    """Run the archived answer grader using the singleton request for every continuation."""

    def __init__(self, sched):
        self.base = sched
        self.reset = sched.reset

    def prefill(self, client, spans):
        assert len(spans) == 1
        return self.base.prefill(client, spans)

    def event(self, client, *, decode_sessions, segmented_uploads):
        [(slot, token)] = decode_sessions
        result = append(self.base, client, slot, token)
        return dict(event="decoded_sessions", tokens=result["tokens"])


def forced_heads(sched, client, members, refs, forced):
    result = {}
    for member, ref in zip(members, refs, strict=True):
        slot, prompt = ref["slot"], member["tokens"]
        scaling.reset(sched, client.proc, prompt[0])
        first = sched.prefill(client, [[slot, 0, prompt, True]], logits=True)
        for pos in range(1, max(POSITIONS)+1):
            if pos == 1:
                event, field = first, "logits"
            else:
                token = forced[member["case"]][pos-2]
                event = append(sched, client, slot, token, pos in POSITIONS)
                assert event["starting_position"] == len(prompt)+pos-2
                field = "last_logits"
            if pos in POSITIONS:
                values = np.asarray(event[field], dtype="<f4").reshape(-1)
                assert values.size == 200058 and np.isfinite(values).all(), (member["case"], pos, field, values.size)
                assert int(values.argmax()) == event["tokens"][0], (member["case"], pos, int(values.argmax()), event["tokens"])
                result[f"{member['case']}/{pos}"] = values
    assert len(result) == 28
    return result


def paired(before, after):
    assert before["case"] == after["case"] and before["slot"] == after["slot"]
    assert len(before["steps"]) == len(after["steps"]) == 63
    totals = [0, 0]
    changed = []
    for idx, (a, b) in enumerate(zip(before["steps"], after["steps"], strict=True), start=2):
        assert a["position"] == b["position"] and a["slot"] == b["slot"] == before["slot"]
        ca, cb = a["counts"], b["counts"]
        diff = [key for key in WORK if ca[key] != cb[key]]
        if diff:
            changed.append(dict(output_position=idx, fields=diff))
        if idx >= 35:
            totals[0] += ca["expert_upload_calls"]
            totals[1] += cb["expert_upload_calls"]
    return dict(case=before["case"], same_ids=before["generated_ids"] == after["generated_ids"],
                changed_work=changed, late_upload_calls=totals, late_seconds=[before["late_seconds"],after["late_seconds"]],
                ttft_s=[before["ttft_s"],after["ttft_s"]])


def score_quality(heads, grades, rounds):
    diffs = differences(*heads)
    prob = {k:float(1/np.exp(v.astype(np.float64)-v.max()).sum()) for k,v in heads[0].items()}
    exact_answers = grades["fields"]["cases"] == grades["segments"]["cases"]
    exact_ids = all(row["ids_match_control"] for rnd in rounds for row in rnd["cases"])
    return dict(heads=diffs, control_top_probability=prob, uncertain_heads=sum(p<=0.9 for p in prob.values()),
                exact_uncertain_heads=sum(p<=0.9 and diffs[k]["fp32_exact"] for k,p in prob.items()),
                exact_answer_paths=exact_answers, exact_http_paths=exact_ids, grades=grades,
                measured_quality_preserved=all(d["fp32_exact"] for d in diffs.values()) and exact_answers and exact_ids)


def traced_step(proc, dest, step, ref, arm, windows):
    index = 0

    def traced(client, slot, inputs, do_append, emit):
        nonlocal index
        index += 1
        prior = ref["steps"][index-1]
        assert inputs == [ref["generated_ids"][index-1]] and slot == prior["slot"] and do_append and emit
        if index not in MARKERS:
            return step(client, slot, inputs, do_append, emit)
        if not windows:
            transfer_trace.timing.activate(proc, dest)
        marker = len(windows)+1
        value, interval = transfer_trace.mark(proc, dest/"window", marker,
                                              lambda: step(client, slot, inputs, do_append, emit))
        tokens, _, event = value
        assert event["starting_position"] == prior["position"] and tokens == [ref["generated_ids"][index]]
        counts = {key:event[key] for key in (*WORK,"expert_upload_calls")}
        windows.append(dict(interval, marker=marker, arm=arm, case=ref["case"], position=index,
                            starting_positions=[prior["position"]], input=[[slot, inputs[0]]], output=tokens, counters=counts))
        return value

    return traced


def price(activity):
    groups = {arm:{(s["case"],s["position"]):s for s in activity["steps"] if s["arm"] == arm} for arm in ARMS}
    assert groups["fields"].keys() == groups["segments"].keys() and len(groups["fields"]) == 4
    rows = []
    for key, a in groups["fields"].items():
        b = groups["segments"][key]
        assert all(a[k] == b[k] for k in ("input","output","starting_positions"))
        rows.append(dict(case=key[0], position=key[1], differing_work=[k for k in WORK if a["counters"][k]!=b["counters"][k]],
                         native_calls=[s["counters"]["expert_upload_calls"] for s in (a,b)],
                         device_calls=[s["h2d_calls"] for s in (a,b)], device_bytes=[s["h2d_bytes"] for s in (a,b)],
                         source_and_stream=[s["h2d_by_stream_and_source"] for s in (a,b)],
                         h2d_ms=[s["h2d_ms"] for s in (a,b)], wall_ms=[s["wall_ms"] for s in (a,b)],
                         kernel_ms=[s["kernel_ms"] for s in (a,b)], idle_ms=[s["idle_ms"] for s in (a,b)]))
    return rows


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    parent, reference = read(here/"parent-result.json"), read(here/"solo-reference.json")
    assert parent["phase"] == reference["phase"] == "complete" and reference["cache"] == "q8"
    assert reference["parent_report_sha256"] == sha(here/"parent-result.json")
    assert reference["gpu"] == parent["gpu"] == common["gpu"] and reference["checkpoint"] == common["checkpoint"]
    assert sha(here/"visit-retention.native") == reference["build"]["binary_sha256"]
    refs = reference["solo"][:4]
    protocol = read(here/"armed.json")
    assert [r["case"] for r in refs] == protocol["cases"]
    by_case = {m["case"]:m for m in members}
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    members = [dict(by_case[r["case"]], context=c) for r,c in zip(refs,contexts,strict=True)]
    idxs = range(len(refs))
    traffic = lambda i,pos:refs[i]["steps"][pos-1]["counts"]["expert_upload_bytes"]
    chosen = (max(idxs,key=lambda i:max(traffic(i,p) for p in MARKERS)),
              min(idxs,key=lambda i:min(traffic(i,p) for p in MARKERS)))
    assert chosen[0] != chosen[1]
    dest = out/f"model-{time.time_ns()}"
    dest.mkdir()
    path = out/"c1-trace.json"
    report = dict(phase="loading", checkpoint=common["checkpoint"], gpu=common["gpu"],
                  package_sha256=common["package_sha256"], cache="q8", directory=dest.name,
                  reference_sha256=sha(here/"solo-reference.json"), arms=ARMS, rounds=[])
    save(path,report)
    windows = []
    with layout(here,dest,engine,loader,model) as physical:
        (dest/"runtime/cache-format").write_text("q8")
        probe, env = transfer_trace.prepare(here,dest)
        assert probe["verified"] and env
        model_load = scaling.load_mixed(cfg,loader,model,physical,prices[str(width)],dest,width,contexts)
        with transfer_trace.loaded(model_load,env) as proc:
            assert sha(Path("/proc")/str(proc.pid)/"exe") == reference["build"]["binary_sha256"]
            ready = read(dest/"ready.json")["ready"]
            assert ready["full_kv_format"] == ready["window_kv_format"] == "q8_group32_f16_scale"
            assert ready["session_contexts"] == contexts and read(dest/"overlay-build.json") == reference["overlay"]
            assert (dest/"trace-start.loaded").exists() and not (dest/"trace-start.active").exists()
            clients = {arm:Admission(old.Options(proc,64,"overlap_gather",True,0),"visit_retained_wave",
                                     segmented_uploads=(arm=="segments")) for arm in ARMS}
            def burst(tag, arm, index, traced=False):
                ref = refs[index]
                scaling.reset(sched,proc,members[0]["tokens"][0])
                fn = traced_step(proc,dest,step,ref,arm,windows) if traced else step
                case = ref["case"]
                row = scaling.solo_burst(here,dest/f"{tag}-{arm}-{case}",sched,clients[arm],fn,members,
                                         {case:ref["generated_ids"]},width,case)
                return dict(row,arm=arm)
            report["phase"] = "timing"
            save(path,report)
            for arm in ARMS:
                burst("warm",arm,0)
            for index, arm in enumerate(("fields","segments","segments","fields")):
                order = idxs if index < 2 else reversed(idxs)
                rows = [burst(str(index),arm,i) for i in order]
                report["rounds"].append(dict(arm=arm, cases=rows, late_tok_s=120/sum(r["late_seconds"] for r in rows),
                                             median_ttft_s=median(r["ttft_s"] for r in rows)))
                save(path,report)
            comparisons = []
            for first, second in ((0,1),(3,2)):
                a,b = [report["rounds"][i] for i in (first,second)]
                comparisons.extend(paired(r,s) for r,s in zip(a["cases"],b["cases"],strict=True))
            originals = {r["case"]:r for r in refs}
            verified_control=[]
            for rnd in report["rounds"]:
                if rnd["arm"] == "fields":
                    for row in rnd["cases"]:
                        prior = originals[row["case"]]
                        verification = paired(prior,row)
                        verification["same_copy_counts"] = all(a["counts"]["expert_upload_calls"]==b["counts"]["expert_upload_calls"]
                            for a,b in zip(prior["steps"],row["steps"],strict=True))
                        verified_control.append(verification)
            report.update(phase="quality",matched_pairs=comparisons,archived_control_checks=verified_control)
            save(path,report)
            forced = read(here/"serving-reference.json")["control_ids"]
            heads = [forced_heads(sched,clients[arm],members,refs,forced) for arm in ARMS]
            grades = {}
            for arm in ARMS:
                scaling.reset(sched,proc,members[0]["tokens"][0])
                folder=dest/f"grades-{arm}"
                folder.mkdir()
                grades[arm]=natural_grades(here,folder,model,protocol,clients[arm],SoloAnswers(sched),members,contexts[:1])
            report["quality"]=score_quality(heads, grades, report["rounds"])
            report["phase"]="profiling"
            save(path,report)
            for arm in ARMS:
                for index in chosen:
                    burst("trace",arm,index,True)
    assert len(windows)==8
    report["activity"]=transfer_trace.activity_report(dest,windows)
    report["transfer_comparison"]=price(report["activity"])
    save(path,dict(report,phase="complete"))
