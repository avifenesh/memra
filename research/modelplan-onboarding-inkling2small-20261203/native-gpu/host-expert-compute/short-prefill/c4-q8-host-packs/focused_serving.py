"""Measure the warm reuse of immutable pinned host expert packs at four users."""

import json
import gzip
from pathlib import Path
import time
from statistics import mean

from cache_control import POSITIONS, load_mixed, natural_grades
from extent_layout import layout
from gather_affinity import observe_workers
from late_cpu import LateCPU
from placement_trial import snapshot
from projection_trial import cold_cache, measure_projections
from host_budget_serving import http_burst
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha
import transfer_trace
from visit_serving import Admission
from select_control import select_control


MODES = ("grouped", "host_packs")
PAIRS = tuple(zip(MODES, MODES[1:]))
DISPATCH = dict.fromkeys(MODES, (401, 48))
WORK = ("expert_cache_hits", "expert_cache_misses", "expert_upload_bytes", "expert_upload_calls",
        "pinned_retained_bytes", "pinned_retained_fills", "gathered_upload_bytes")


class DecodeOptions:
    def __init__(self, native, arm, shortlist, capture=False):
        self.native = native
        self.proc = native.proc
        self.stdin = self
        self.arm = arm
        self.shortlist = shortlist
        self.capture = capture

    def write(self, line):
        request = json.loads(line)
        if request.get("decode_sessions"):
            if self.capture: request["capture_expert_routes"] = True
            request.update(joint_q8_attention=True, router_shortlist=self.shortlist,
                           expert_wave_transfer=("overlap_gather_cached_retained" if self.arm == "host_packs"
                                                 else "overlap_gather_grouped_retained"))
        return self.native.stdin.write(json.dumps(request) + "\n")

    def flush(self):
        self.native.stdin.flush()


def check_staging(n, arm):
    assert n["joint_q8_layers"] == 48 and 0 < n["pinned_retained_packs"] <= n["pinned_retained_fills"]
    hits = n.get("retained_host_hit_bytes", 0)
    assert 0 <= hits <= n["pinned_retained_bytes"] and (arm == "host_packs" or hits == 0)


def validate_rounds(trial, before, after):
    assert [r["arm"] for r in trial["rounds"]] == [before, after, after, before]
    for i, j in ((0, 1), (3, 2)):
        a, b = trial["rounds"][i], trial["rounds"][j]
        assert a["workload_sha256"] == b["workload_sha256"]
        assert a["full_width_continuation_steps"] == b["full_width_continuation_steps"] == 30
        for x, y in zip(a["decode_profile"][-30:], b["decode_profile"][-30:], strict=True):
            assert x["positions"] == y["positions"]
            if a["matched_ids"] and b["matched_ids"]:
                assert all(x["counters"][k] == y["counters"][k] for k in (*WORK, "pinned_retained_packs"))
        for row in (a, b):
            samples = [r["counters"] for r in row["decode_profile"][-30:]]
            for n in samples: check_staging(n, row["arm"])
            row["host_packs_per_grant"] = {k:mean(n.get(k,0) for n in samples) for k in (
                "retained_host_hit_bytes", "pinned_retained_bytes", "pinned_retained_prepare_ns", "pinned_retained_wait_ns")}


def price_trace(activity, shortlist):
    rows=[]
    for position in (34,36):
        a,b = [s for s in activity["steps"] if s["position"] == position]
        assert [a["arm"],b["arm"]] == list(MODES)
        assert all(a[k] == b[k] for k in ("input","output","starting_positions"))
        assert all(a["counters"][k] == b["counters"][k] for k in (*WORK,"pinned_retained_packs"))
        for v in (a,b):
            n=v["counters"]; check_staging(n,v["arm"])
            for name,count in (("ragged_q8_scores",48),("ragged_q8_fold",48),
                               ("inkling_router_topk<",48 if shortlist else 0),("ink2g_route_kernel(",0 if shortlist else 48)):
                assert sum(k["calls"] for k in v["kernels_by_time"] if name in k["kernel"]) == count
            rows.append(dict(arm=v["arm"], position=position, hit_bytes=n.get("retained_host_hit_bytes",0),
                retained_bytes=n["pinned_retained_bytes"],prepare_ms=n["pinned_retained_prepare_ns"]/1e6,
                wait_ms=n["pinned_retained_wait_ns"]/1e6, kernel_ms=v["kernel_ms"],
                exposed_h2d_ms=v["h2d_outside_kernels_ms"], overlap_ms=v["overlap_ms"], idle_ms=v["idle_ms"]))
    return rows


def host_memory():
    lines=(l.split(":",1) for l in Path("/proc/meminfo").read_text().splitlines())
    return {k:int(v.split()[0])*1024 for k,v in lines if k in ("MemTotal","MemAvailable","Active(anon)","Cached","Mlocked")}


class ColdHostPacks:
    def __init__(self, sched, proc, budget, allocated):
        self.base, self.proc, self.budget, self.allocated = sched, proc, budget, allocated
        self.resets = 0

    def __getattr__(self, name):
        return getattr(self.base,name)

    def event(self, client, **request):
        result=self.base.event(client, **request)
        if request.get("cold_decode_cache") is True:
            cleared=self.base.event(self.proc,retained_host_pack_budget=self.budget)
            assert cleared==dict(event="retained_host_packs",allocated_bytes=self.allocated)
            self.resets+=1
        return result


def reserve(sched,proc):
    attempts=[]
    for gib in (8,4,2,1):
        budget=gib<<30
        before=host_memory(); start=time.monotonic_ns()
        event=sched.event(proc,retained_host_pack_budget=budget)
        attempts.append(dict(budget=budget,event=event,setup_s=(time.monotonic_ns()-start)/1e9,
                             host_before=before,host_after=host_memory()))
        if event.get("event")=="retained_host_packs":
            size=event["allocated_bytes"]; assert 0 < size <= budget
            return ColdHostPacks(sched,proc,budget,size),attempts
        if event.get("event")!="error" or "pinned retained pack bytes" not in event.get("message",""):
            raise RuntimeError(f"Host pack setup failed: {event}")
    raise RuntimeError(f"No model-resident pinned arena could be allocated: {attempts}")


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    previous, protocol = read(here / "pinned-result.json"), read(here / "armed.json")
    base = read(here / "parent-result.json")["arms"]["q8"]
    build = read(here / "cache-build.json")
    assert previous["phase"] == "complete" and previous["measured_quality_preserved"]
    assert previous["checkpoint"] == common["checkpoint"] and previous["gpu"] == common["gpu"]
    parent = read(here / "joint-parent.json")
    verified = read(here / "joint-parent-http.json")
    assert sha(here / "joint-parent.json") == verified["report_sha256"]
    assert parent["phase"] == "complete" and parent["checkpoint"] == common["checkpoint"] and parent["gpu"] == common["gpu"]
    lineage=read(here / "native-lineage.json")
    assert [parent["build"]["native_commit"],build["parent_commit"]] == [lineage[0]["parent_commit"],lineage[-1]["native_commit"]]
    assert all(a["native_commit"]==b["parent_commit"] for a,b in zip(lineage,lineage[1:]))
    selected = select_control(verified)
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    verified_grants(here, members, 2304, joint=True)
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    indexed = {m["case"]: m for m in members}
    members = [dict(indexed[k], context=c) for k, c in zip(protocol["cases"], contexts, strict=True)]
    assert contexts == [262144, 820, 820, 820] and sum(len(m["tokens"]) for m in members) == 795
    ids = base["rounds"][0]["generated_ids"]
    forced = read(here / "serving-reference.json")["control_ids"]
    grants = [[[i, 0, len(m["tokens"])] for i, m in enumerate(members)]]
    rules = read(here / "eight-projections.json")["rules"]["eight"]
    assert len(rules) == 8 and rules[:6] == previous["projection_rules"]
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    path = out / "c4-host-packs.json"
    data = dict(phase="loading", checkpoint=common["checkpoint"], gpu=common["gpu"], cache="q8", concurrency=4,
                package_sha256=common["package_sha256"], build=build, directory=dest.name, timed_pairs=PAIRS,
                previous_sha256=sha(here / "pinned-result.json"),
                projection_rules=rules, control_policy=selected, trials={})
    save(path, data)
    with layout(here, dest, engine, loader, model) as physical:
        (dest / "runtime/cache-format").write_text("q8")
        probe, env = transfer_trace.prepare(here, dest)
        assert probe["verified"] and env
        load = load_mixed(cfg, loader, model, physical, prices[str(width)], dest, width, contexts)
        with transfer_trace.loaded(load, env) as proc:
            assert sha(Path("/proc") / str(proc.pid) / "exe") == build["binary_sha256"]
            assert (dest / "trace-start.loaded").is_file() and not (dest / "trace-start.active").exists()
            assert read(dest / "overlay-build.json") == read(here / "q8-transfer-reference.json")["overlay"]
            ready = read(dest / "ready.json")["ready"]
            for key in ("session_contexts", "full_kv_format", "window_kv_format", "session_state_bytes",
                        "fixed_experts", "decode_cache_bytes", "shared_expert_upload_bytes"):
                assert ready[key] == base["ready"][key]
            sched, data["host_reservations"] = reserve(sched,proc)
            save(path,data)
            options = old.Options(proc, 64, "overlap_gather", True, 0)
            schedule = "decayed_visit_retained_wave" if selected["decay"] else "visit_retained_wave"
            clients = {arm: Admission(DecodeOptions(options, arm, selected["shortlist"]), schedule, segmented_uploads=False,
                                      projection_rules=rules) for arm in MODES}
            workers = snapshot(proc.pid)
            data["phase"] = "checking_control"
            save(path, data)
            measured_heads, measured_grades = {}, {}

            def heads(arm):
                if arm not in measured_heads:
                    cold_cache(sched, proc, members[0]["tokens"][0])
                    measured_heads[arm] = quality(clients[arm], sched, members, grants, forced, positions=POSITIONS)[0]
                return measured_heads[arm]

            def grades(arm):
                if arm not in measured_grades:
                    cold_cache(sched, proc, members[0]["tokens"][0])
                    folder = dest / f"grades-{arm}"
                    folder.mkdir()
                    measured_grades[arm] = natural_grades(here, folder, model, protocol, clients[arm], sched, members, contexts)
                return measured_grades[arm]

            def publish(trial):
                data["phase"] = trial["phase"] if trial["phase"] != "complete" else "checking"
                data["trials"][after] = trial
                save(path, data)

            control = differences(heads("grouped"), heads("grouped"))
            assert len(control) == 28 and all(v["sha256"] == base["heads"][k]["sha256"] for k, v in control.items())
            base_answers = previous["trial"]["answer_grades"]["cases"]
            assert grades("grouped")["cases"] == base_answers
            for before, after in PAIRS:
                folder = dest / f"{before}-to-{after}"
                folder.mkdir()
                measure_projections(here, folder, proc, sched, step, members, ids, width, clients,
                    heads(before), grades(before), observe_workers(proc.pid, workers),
                    lambda: heads(after), lambda: grades(after), publish, arms=(before, after),
                    expected_dispatch=DISPATCH,
                    late_observer=lambda: LateCPU(proc.pid, workers, users=4, prefix=34, output=64))
                validate_rounds(data["trials"][after], before, after)
            data["quality"] = {}
            uncertain = {k for k, v in base["heads"].items() if v["control_top_probability"] <= 0.9}
            for arm in MODES:
                diffs = differences(heads("grouped"), heads(arm))
                exact = {k for k, d in diffs.items() if d["fp32_exact"]}
                answers = grades(arm)
                rounds = [r for trial in data["trials"].values() for r in trial["rounds"] if r["arm"] == arm]
                paths = all(r["generated_ids"] == ids for r in rounds)
                data["quality"][arm] = dict(heads=diffs, exact_heads=len(exact), uncertain_heads=len(uncertain),
                    exact_uncertain_heads=len(exact & uncertain), answer_grades=answers, exact_http_paths=paths,
                    measured_quality_preserved=len(exact) == 28 and answers["cases"] == base_answers and paths)
            data["phase"] = "profiling"
            save(path, data)
            # Collect a full normal Layby burst after timing. Its response payload and wall time are excluded from throughput.
            cold_cache(sched,proc,members[0]["tokens"][0])
            traced=Admission(DecodeOptions(options,"host_packs",selected["shortlist"],capture=True),schedule,
                             segmented_uploads=False,projection_rules=rules)
            folder=dest/"route-history"
            row=http_burst(here,folder,dict(arm="host_packs",profile_gather=True,capture_routes=True),
                           sched,traced,step,members,ids,width,64)
            assert {k:v["ids"] for k,v in row["users"].items()} == ids
            source=folder/"expert-routes.json.gz"
            assert sha(source)==row["expert_route_archive_sha256"]
            records=json.loads(gzip.decompress(source.read_bytes()))
            assert len(records)==len(row["decode_steps"])==63
            timed=[r for r in data["trials"]["host_packs"]["rounds"] if r["arm"]=="host_packs"]
            matches=[]
            for rnd in timed:
                exact=0
                for cap,ref in zip(records,rnd["decode_profile"],strict=True):
                    at=[[sid,pos] for (sid,_),pos in zip(cap["batch"],cap["starting_positions"],strict=True)]
                    fields=("expert_upload_bytes","gathered_upload_bytes","pinned_retained_bytes","retained_host_hit_bytes")
                    exact += at==ref["positions"] and all(cap["counters"].get(k,0)==ref["counters"].get(k,0) for k in fields)
                matches.append(exact)
            data["route_capture"]=dict(archive_sha256=sha(source), grants=len(records),
                                       timed_matching_grants=matches, package_sha256=common["package_sha256"])
            source.replace(out/"expert-routes.json.gz")
            windows = []
            if all(v["exact_http_paths"] for v in data["quality"].values()):
                recorded = data["trials"]["host_packs"]["rounds"][0]["decode_profile"]
                windows = transfer_trace.capture(proc, dest, sched, clients, members, ids, recorded,
                                                 arms=tuple(MODES), positions=(34, 36))
        if windows:
            activity = transfer_trace.activity_report(dest, windows)
            data["host_pack_activity"] = price_trace(activity, selected["shortlist"])
            data["activity"] = activity
    assert sched.resets >= 6
    data["observed_cold_resets"] = sched.resets
    save(path, dict(data, phase="complete"))
