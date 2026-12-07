"""Measure cumulative projection and expert-retention changes on a single pinned model load."""

from pathlib import Path
from time import time_ns

from cache_control import POSITIONS, load_mixed, natural_grades
from extent_layout import layout
from gather_affinity import observe_workers
from late_cpu import LateCPU
from pinned_trial import DecodeTransfer
from placement_trial import snapshot
from projection_trial import cold_cache, measure_projections
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha
import transfer_trace
from visit_serving import Admission


ARMS = ("six_pinned", "eight_pinned", "eight_pinned_decay")
PAIRS = ((ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[0], ARMS[2]))
EXPECTED = dict(zip(ARMS, ((384, 48), (401, 48), (401, 48)), strict=True))


def clients_for(options, rules):
    clients = {}
    for i, arm in enumerate(ARMS):
        schedule = "decayed_visit_retained_wave" if i == 2 else "visit_retained_wave"
        clients[arm] = Admission(DecodeTransfer(options, "overlap_gather_pinned_retained"), schedule,
                                 segmented_uploads=False, projection_rules=rules["six" if i == 0 else "eight"])
    return clients


def validate_steps(trial, pair):
    a, b = pair
    rows = trial["rounds"]
    assert [r["arm"] for r in rows] == [a, b, b, a]
    for first, second in ((0, 1), (3, 2)):
        before, after = rows[first], rows[second]
        assert before["workload_sha256"] == after["workload_sha256"]
        for row in (before, after):
            assert row["full_width_continuation_steps"] == row["late_cpu"]["full_width_grants"] == 30
            assert row["late_cpu"]["complete"]
            late = row["decode_profile"][-30:]
            assert all(len(s["positions"]) == 4 for s in late)
            assert all(0 <= s["counters"].get("pinned_retained_bytes", 0) <= s["counters"].get("deferred_retained_bytes", 0) for s in late)
            assert sum(s["counters"].get("pinned_retained_bytes", 0) for s in late) > 0
        for x, y in zip(before["decode_profile"][-30:], after["decode_profile"][-30:], strict=True):
            assert x["positions"] == y["positions"]
            if pair == PAIRS[0] and before["matched_ids"] and after["matched_ids"]:
                for k in ("expert_upload_bytes", "expert_cache_hits", "expert_cache_misses", "pinned_retained_bytes"):
                    assert x["counters"].get(k, 0) == y["counters"].get(k, 0)


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    baseline = read(here / "parent-result.json")["arms"]["q8"]
    projections = read(here / "eight-projections.json")
    pinned = read(here / "pinned-result.json")
    decay = read(here / "decay-result.json")
    assert all(r["phase"] == "complete" and r["checkpoint"] == common["checkpoint"] and r["gpu"] == common["gpu"]
               for r in (pinned, projections, decay))
    assert pinned["measured_quality_preserved"] and projections["quality"]["eight"]["measured_quality_preserved"] and decay["quality_preserved"]
    rules = projections["rules"]
    assert len(rules["eight"]) == 8 and rules["eight"][:6] == rules["six"] == pinned["projection_rules"] == decay["projection_rules"]
    protocol, build = read(here / "armed.json"), read(here / "cache-build.json")
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    assert build["parent_commit"] == pinned["build"]["native_commit"]
    verified_grants(here, members, 2304, joint=True)
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    indexed = {m["case"]: m for m in members}
    members = [dict(indexed[k], context=c) for k, c in zip(protocol["cases"], contexts, strict=True)]
    assert contexts == [262144, 820, 820, 820] and sum(len(m["tokens"]) for m in members) == 795
    grants = [[[i, 0, len(m["tokens"])] for i, m in enumerate(members)]]
    ids = baseline["rounds"][0]["generated_ids"]
    reference_ids = read(here / "serving-reference.json")["control_ids"]
    forced = {k: reference_ids[k] for k in ids}
    dest = out / f"model-{time_ns()}"
    dest.mkdir()
    path = out / "c4-combined.json"
    data = dict(phase="loading", directory=dest.name, timed_pairs=PAIRS, trials={}, build=build,
                checkpoint=common["checkpoint"], gpu=common["gpu"], package_sha256=common["package_sha256"],
                input_sha256={f:sha(here/f) for f in ("eight-projections.json","pinned-result.json","decay-result.json")})
    save(path, data)
    with layout(here, dest, engine, loader, model) as physical:
        (dest / "runtime/cache-format").write_text("q8")
        probe, env = transfer_trace.prepare(here, dest)
        assert probe["verified"] and env
        load = load_mixed(cfg, loader, model, physical, prices[str(width)], dest, width, contexts)
        with transfer_trace.loaded(load, env) as proc:
            assert sha(Path("/proc")/str(proc.pid)/"exe") == build["binary_sha256"]
            assert (dest/"trace-start.loaded").is_file() and not (dest/"trace-start.active").exists()
            assert read(dest/"overlay-build.json") == projections["overlay"]
            ready = read(dest/"ready.json")["ready"]
            for field in ("session_contexts","session_state_bytes","full_kv_format","window_kv_format",
                          "fixed_experts","decode_cache_bytes","shared_expert_upload_bytes"):
                assert ready[field] == baseline["ready"][field]
            clients = clients_for(old.Options(proc, 64, "overlap_gather", True, 0), rules)
            workers, heads, grades = snapshot(proc.pid), {}, {}
            data["phase"] = "quality"
            save(path, data)
            for arm in ARMS:
                cold_cache(sched, proc, members[0]["tokens"][0])
                heads[arm], _ = quality(clients[arm], sched, members, grants, forced, positions=POSITIONS)
                cold_cache(sched, proc, members[0]["tokens"][0])
                grade_dir = dest / ("grades-" + arm)
                grade_dir.mkdir()
                grades[arm] = natural_grades(here, grade_dir, model, protocol, clients[arm], sched, members, contexts)
            base_heads = baseline["heads"]
            control = differences(heads[ARMS[0]], heads[ARMS[0]])
            assert len(control) == 28 and all(d["sha256"] == base_heads[k]["sha256"] for k, d in control.items())
            assert grades[ARMS[0]]["cases"] == baseline["answer_grades"]["cases"]
            for pair in PAIRS:
                a, b = pair
                name = f"{a}-to-{b}"
                folder = dest / name
                folder.mkdir()
                def publish(trial):
                    data["phase"] = "checking" if trial["phase"] == "complete" else trial["phase"]
                    data["trials"][name] = trial
                    save(path, data)
                measure_projections(here, folder, proc, sched, step, members, ids, width, clients,
                    heads[a], grades[a], observe_workers(proc.pid, workers), lambda: heads[b], lambda: grades[b],
                    publish, arms=pair, expected_dispatch=EXPECTED,
                    late_observer=lambda: LateCPU(proc.pid, workers, users=4, prefix=34, output=64))
                validate_steps(data["trials"][name], pair)
            data["quality"] = {}
            uncertain = {k for k,d in base_heads.items() if d["control_top_probability"] <= .9}
            for arm in ARMS:
                diff = differences(heads[ARMS[0]], heads[arm])
                exact = {k for k,d in diff.items() if d["sha256"] == base_heads[k]["sha256"]}
                paths = all(r["generated_ids"] == ids for t in data["trials"].values() for r in t["rounds"] if r["arm"] == arm)
                answers = grades[arm]["cases"] == baseline["answer_grades"]["cases"]
                data["quality"][arm] = dict(exact_heads=len(exact), uncertain=len(uncertain),
                    exact_uncertain=len(exact & uncertain), answer_grades=grades[arm], exact_http_paths=paths,
                    measured_quality_preserved=len(exact)==28 and paths and answers)
            data["phase"] = "profiling"
            save(path, data)
            windows = []
            if all(q["exact_http_paths"] for q in data["quality"].values()):
                recorded = next(iter(data["trials"].values()))["rounds"][0]["decode_profile"]
                windows = transfer_trace.capture(proc, dest, sched, clients, members, ids, recorded, arms=ARMS, positions=(34, 36))
        if windows:
            data["activity"] = transfer_trace.activity_report(dest, windows)
            assert len(data["activity"]["steps"]) == 6
    save(path, dict(data, phase="complete"))
