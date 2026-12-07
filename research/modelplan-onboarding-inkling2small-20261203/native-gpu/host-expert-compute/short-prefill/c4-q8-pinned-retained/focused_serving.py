"""Compare pageable and pinned retained fills with the same upload schedule and projection rules."""

import json
from pathlib import Path
import subprocess
import time

from cache_control import POSITIONS, load_mixed, natural_grades
from extent_layout import layout
from gather_affinity import observe_workers
from late_cpu import LateCPU
from placement_trial import snapshot
from projection_trial import cold_cache, measure_projections
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha
import transfer_trace
from visit_serving import Admission


MODES = {"deferred":"overlap_gather_deferred_retained", "pinned":"overlap_gather_pinned_retained"}


class DecodeTransfer:
    def __init__(self, options, mode):
        self.proc = options.proc
        self.options = options
        self.mode = mode
        self.stdin = self

    def write(self, line):
        request = json.loads(line)
        if request.get("decode_sessions"):
            request["expert_wave_transfer"] = self.mode
        return self.options.stdin.write(json.dumps(request)+"\n")

    def flush(self):
        self.options.stdin.flush()


def verify_rounds(result):
    counts = {}
    for row in result["rounds"]:
        late = row["decode_profile"][-30:]
        assert len(late) == row["full_width_continuation_steps"] == 30
        arm = row["arm"]
        totals = dict.fromkeys(("deferred_retained_bytes","pinned_retained_bytes","pinned_retained_fills",
                                "pinned_retained_prepare_ns","pinned_retained_wait_ns"),0)
        for step in late:
            native = step["counters"]
            assert native["deferred_retained_bytes"] > 0
            payload = native.get("pinned_retained_bytes",0)
            assert 0 <= payload <= native["deferred_retained_bytes"]
            assert (payload > 0) == (arm=="pinned") == (native.get("pinned_retained_fills",0)>0)
            if payload:
                assert native["pinned_retained_prepare_ns"]>0 and native["pinned_retained_wait_ns"]>=0
            for key in totals:
                totals[key] += native.get(key,0)
        counts.setdefault(arm,[]).append(totals)
        assert row["late_dispatch_counts"] == [(384,48)] or row["late_dispatch_counts"] == [[384,48]]
    assert set(counts) == set(MODES) and all(len(samples)==2 for samples in counts.values())
    for i,j in ((0,1),(3,2)):
        control,candidate = (result["rounds"][n] for n in (i,j))
        assert control["arm"]=="deferred" and candidate["arm"]=="pinned"
        for a,b in zip(control["decode_profile"][-30:],candidate["decode_profile"][-30:],strict=True):
            assert a["positions"]==b["positions"]
            for key in ("expert_upload_bytes","expert_cache_hits","expert_cache_misses",
                        "deferred_retained_bytes","gathered_upload_bytes"):
                assert a["counters"][key]==b["counters"][key],key
    return counts


def source_comparison(activity):
    ordered = {arm:[s for s in activity["steps"] if s["arm"]==arm] for arm in MODES}
    comparisons = []
    for control,candidate in zip(*ordered.values(),strict=True):
        assert all(control[k]==candidate[k] for k in ("position","input","output","starting_positions"))
        for key in ("deferred_retained_bytes","expert_upload_bytes","expert_cache_hits","expert_cache_misses"):
            assert control["counters"][key]==candidate["counters"][key],key
        def source(step, name, value):
            return sum(s[value] for s in step["h2d_by_stream_and_source"] if s["source"]==name)
        copies = candidate["counters"]["pinned_retained_bytes"]
        pinned_delta = source(candidate,"pinned","bytes")-source(control,"pinned","bytes")
        comparisons.append(dict(position=candidate["position"],measured_pinned_byte_change=pinned_delta,
            native_packed_bytes=copies, matched_conversion_bytes=pinned_delta==copies,
            pageable_bytes_change=source(candidate,"pageable","bytes")-source(control,"pageable","bytes"),
            H2D_calls_reduction=control["h2d_calls"]-candidate["h2d_calls"],
            grant_ms_saved=control["wall_ms"]-candidate["wall_ms"],H2D_ms_saved=control["h2d_ms"]-candidate["h2d_ms"],
            host_pack_ms=candidate["counters"]["pinned_retained_prepare_ns"]/1e6,
            host_slot_wait_ms=candidate["counters"]["pinned_retained_wait_ns"]/1e6))
    assert [s["position"] for s in comparisons]==list(transfer_trace.POSITIONS)
    return comparisons


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    previous = read(here/"q8-transfer-reference.json")
    parent, protocol = read(here/"parent-result.json"), read(here/"armed.json")
    control = parent["arms"]["q8"]
    leader = previous["quality"]["six_shapes"]
    assert previous["phase"]=="complete" and previous["cache"]=="q8" and leader["measured_quality_preserved"]
    assert previous["checkpoint"] == parent["checkpoint"] == common["checkpoint"]
    assert previous["gpu"] == parent["gpu"] == common["gpu"] and previous["build"] == parent["build"]
    build = read(here/"cache-build.json")
    assert build["baseline_binary_sha256"] == previous["build"]["binary_sha256"]
    assert build["parent_commit"] == previous["build"]["native_commit"]
    assert sha(here/"visit-retention.native") == build["binary_sha256"]
    assert previous["parent_report_sha256"] == sha(here/"parent-result.json")
    verified_grants(here,members,2304,joint=True)
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    by_case = {m["case"]:m for m in members}
    members = [dict(by_case[k],context=c) for k,c in zip(protocol["cases"],contexts,strict=True)]
    assert contexts == [262144,820,820,820] and sum(len(m["tokens"]) for m in members)==795
    ids = control["rounds"][0]["generated_ids"]
    ref = read(here/"serving-reference.json")
    forced = {k:ref["control_ids"][k] for k in ids}
    grants = [[[i,0,len(m["tokens"])] for i,m in enumerate(members)]]
    dest = out/f"model-{time.time_ns()}"
    dest.mkdir()
    path = out/"c4-transfer.json"
    result = dict(phase="loading", checkpoint=previous["checkpoint"], gpu=previous["gpu"], cache="q8",
        concurrency=4, directory=dest.name, package_sha256=common["package_sha256"], build=build,
        winning_projection_reference_sha256=sha(here/"q8-transfer-reference.json"),
        projection_rules=previous["rules"]["six_shapes"], transfer_modes=MODES)
    save(path,result)
    with layout(here,dest,engine,loader,model) as physical:
        (dest/"runtime/cache-format").write_text("q8")
        try:
            probe, env = transfer_trace.prepare(here,dest)
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            probe, env = dict(verified=False,error=str(error)), {}
        result["trace"] = dict(probe=probe)
        load = load_mixed(cfg,loader,model,physical,prices[str(width)],dest,width,contexts)
        windows = []
        with transfer_trace.loaded(load,env) as proc:
            assert sha(Path("/proc")/str(proc.pid)/"exe") == build["binary_sha256"]
            assert read(dest/"overlay-build.json") == previous["overlay"]
            ready = read(dest/"ready.json")["ready"]
            for key in ("session_contexts","session_state_bytes","full_kv_format","window_kv_format",
                        "fixed_experts","decode_cache_bytes","shared_expert_upload_bytes"):
                assert ready[key] == control["ready"][key]
            assert not (dest/"trace-start.active").exists()
            options = old.Options(proc,64,"overlap_gather",True,0)
            clients = {arm:Admission(DecodeTransfer(options,mode),"visit_retained_wave",
                        segmented_uploads=False,projection_rules=result["projection_rules"]) for arm,mode in MODES.items()}
            def heads(arm):
                return quality(clients[arm],sched,members,grants,forced,positions=POSITIONS)[0]
            def grades(arm):
                folder = dest/("grades-"+arm)
                folder.mkdir()
                return natural_grades(here,folder,model,protocol,clients[arm],sched,members,contexts)
            cold_cache(sched,proc,members[0]["tokens"][0])
            result["phase"]="quality"
            save(path,result)
            original = heads("deferred")
            expected = differences(original,original)
            assert len(expected)==28 and set(expected)==set(control["heads"])
            assert all(v["sha256"]==control["heads"][k]["sha256"] for k,v in expected.items())
            original_grades = grades("deferred")
            assert original_grades["cases"]==leader["answer_grades"]["cases"]
            workers = snapshot(proc.pid)
            def publish(trial):
                result.update(phase="checking" if trial["phase"]=="complete" else trial["phase"],trial=trial)
                save(path,result)
            measure_projections(here,dest,proc,sched,step,members,ids,width,clients,original,original_grades,
                observe_workers(proc.pid,workers),lambda:heads("pinned"),lambda:grades("pinned"),publish,
                arms=tuple(MODES),expected_dispatch=dict.fromkeys(MODES,(384,48)),
                late_observer=lambda:LateCPU(proc.pid,workers,users=4,prefix=34,output=64))
            trial = result["trial"]
            result["retained_transfer_counters"] = verify_rounds(trial)
            result["measured_quality_preserved"] = trial["measured_quality_preserved"]
            if env and (dest/"trace-start.loaded").is_file() and all(r["matched_ids"] for r in trial["rounds"]):
                result["phase"]="profiling"
                save(path,result)
                try:
                    windows = transfer_trace.capture(proc,dest,sched,clients,members,ids,
                        trial["rounds"][0]["decode_profile"],arms=tuple(MODES),positions=transfer_trace.POSITIONS)
                except (AssertionError,OSError,RuntimeError,ValueError) as error:
                    result["trace"]["error"] = f"{type(error).__name__} during replay: {error}"
        if windows:
            try:
                activity = transfer_trace.activity_report(dest,windows)
                result["trace"]["activity"] = activity
                result["trace"]["paired_sources"] = source_comparison(activity)
            except (AssertionError,OSError,RuntimeError,ValueError) as error:
                result["trace"]["error"] = f"{type(error).__name__} during trace analysis: {error}"
    save(path,dict(result,phase="complete"))
