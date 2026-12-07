"""Measure moving retained expert fills onto the upload stream at fixed six-shape Q8 dispatch."""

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


MODES = {"immediate":"overlap_gather", "deferred":"overlap_gather_deferred_retained"}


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
        observed = [s["counters"].get("deferred_retained_bytes",0) for s in late]
        should_defer = row["arm"] == "deferred"
        assert all((v > 0) == should_defer for v in observed)
        counts.setdefault(row["arm"],[]).append(sum(observed))
        assert row["late_dispatch_counts"] == [(384,48)] or row["late_dispatch_counts"] == [[384,48]]
    assert set(counts) == set(MODES) and all(len(samples)==2 for samples in counts.values())
    return counts


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    previous = read(here/"q8-transfer-reference.json")
    parent, protocol = read(here/"parent-result.json"), read(here/"armed.json")
    control = parent["arms"]["q8"]
    leader = previous["quality"]["six_shapes"]
    assert previous["phase"]=="complete" and previous["cache"]=="q8" and leader["measured_quality_preserved"]
    assert previous["checkpoint"] == parent["checkpoint"] == common["checkpoint"]
    assert previous["gpu"] == parent["gpu"] == common["gpu"] and previous["build"] == parent["build"]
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
        concurrency=4, directory=dest.name, package_sha256=common["package_sha256"], build=previous["build"],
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
            assert sha(Path("/proc")/str(proc.pid)/"exe") == previous["build"]["binary_sha256"]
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
            original = heads("immediate")
            expected = differences(original,original)
            assert len(expected)==28 and set(expected)==set(control["heads"])
            assert all(v["sha256"]==control["heads"][k]["sha256"] for k,v in expected.items())
            original_grades = grades("immediate")
            assert original_grades["cases"]==leader["answer_grades"]["cases"]
            workers = snapshot(proc.pid)
            def publish(trial):
                result.update(phase="checking" if trial["phase"]=="complete" else trial["phase"],trial=trial)
                save(path,result)
            measure_projections(here,dest,proc,sched,step,members,ids,width,clients,original,original_grades,
                observe_workers(proc.pid,workers),lambda:heads("deferred"),lambda:grades("deferred"),publish,
                arms=tuple(MODES),expected_dispatch=dict.fromkeys(MODES,(384,48)),
                late_observer=lambda:LateCPU(proc.pid,workers,users=4,prefix=34,output=64))
            trial = result["trial"]
            result["deferred_bytes_per_round"] = verify_rounds(trial)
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
                result["trace"]["activity"] = transfer_trace.report(dest,windows)
            except (AssertionError,OSError,RuntimeError,ValueError) as error:
                result["trace"]["error"] = f"{type(error).__name__} during trace analysis: {error}"
    save(path,dict(result,phase="complete"))
