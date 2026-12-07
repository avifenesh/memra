"""Measure extra projection rules, grouped retained staging and joint Q8 attention."""

import json
from pathlib import Path
import subprocess
import time
from statistics import mean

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


MODES = ("six", "eight", "grouped", "joint")
PAIRS = tuple(zip(MODES, MODES[1:]))
DISPATCH = {"six": (384, 48), "eight": (401, 48), "grouped": (401, 48), "joint": (401, 48)}
DMA_TEST = "inkling2_gpu::wave_gather::tests::grouped_retained_dma_survives_partial_submission_and_slot_reuse"
WORK = ("expert_cache_hits", "expert_cache_misses", "expert_upload_bytes", "expert_upload_calls",
        "deferred_retained_bytes", "pinned_retained_bytes", "pinned_retained_fills", "gathered_upload_bytes")


class DecodeOptions:
    def __init__(self, native, arm):
        self.native = native
        self.proc = native.proc
        self.stdin = self
        self.arm = arm

    def write(self, line):
        request = json.loads(line)
        if request.get("decode_sessions"):
            grouped = self.arm in ("grouped", "joint")
            request["expert_wave_transfer"] = "overlap_gather_grouped_retained" if grouped else "overlap_gather_pinned_retained"
            request["joint_q8_attention"] = self.arm == "joint"
        return self.native.stdin.write(json.dumps(request) + "\n")

    def flush(self):
        self.native.stdin.flush()


def check_staging(n, arm):
    fills, packs = n["pinned_retained_fills"], n["pinned_retained_packs"]
    assert 0 < packs <= fills and n["pinned_retained_bytes"] > 0
    assert arm in ("grouped", "joint") or packs == fills
    joint = n.get("joint_q8_layers", 0)
    assert 0 <= joint <= 48 and (arm == "joint" or joint == 0)


def validate_rounds(trial, before, after):
    assert [r["arm"] for r in trial["rounds"]] == [before, after, after, before]
    for (i, j), pair in zip(((0, 1), (3, 2)), trial["pairs"], strict=True):
        left, right = trial["rounds"][i], trial["rounds"][j]
        assert left["full_width_continuation_steps"] == right["full_width_continuation_steps"] == 30
        for step, a, b in zip(pair["steps"], left["decode_profile"][-30:], right["decode_profile"][-30:], strict=True):
            assert a["positions"] == b["positions"]
            if step["output_token"] <= pair["wholly_matched_prefix_tokens"] + 1:
                assert all(a["counters"][key] == b["counters"][key] for key in WORK)
        for row in (left, right):
            samples = [r["counters"] for r in row["decode_profile"][-30:]]
            for n in samples:
                check_staging(n, row["arm"])
            row["packing_per_grant"] = {key: mean(s[key] for s in samples) for key in (
                "pinned_retained_packs", "pinned_retained_fills", "pinned_retained_prepare_ns",
                "pinned_retained_wait_ns", "gathered_prepare_ns", "gathered_wait_ns")}
            row["joint_q8_layers_per_grant"] = mean(s.get("joint_q8_layers", 0) for s in samples)


def price_trace(activity):
    terms = ("ink2g_attn_scores_kernel", "ink2g_attn_fold_kernel", "ragged_q8_scores", "ragged_q8_fold")
    result = []
    for step in activity["steps"]:
        n = step["counters"]
        check_staging(n, step["arm"])
        joint = n.get("joint_q8_layers", 0)
        rows = [[r for r in step["kernels_by_time"] if term in r["kernel"]] for term in terms]
        assert [sum(r["calls"] for r in family) for family in rows] == [(48-joint)*4, (48-joint)*4, joint, joint]
        generic = sum(r["calls"] for r in step["kernels_by_time"] if "ink2g_sgemm_bf16_kernel" in r["kernel"])
        assert generic == (17 if step["arm"] == "six" else 0)
        result.append(dict(arm=step["arm"], position=step["position"], joint_layers=joint,
            retained_fills=n["pinned_retained_fills"], pack_submissions=n["pinned_retained_packs"],
            attention_ms=sum(r["milliseconds"] for family in rows for r in family),
            kernel_ms=step["kernel_ms"], h2d_bytes=step["h2d_bytes"],
            exposed_h2d_ms=step["h2d_outside_kernels_ms"], idle_ms=step["idle_ms"]))
    for position in (34, 36):
        steps = [s for s in activity["steps"] if s["position"] == position]
        assert [s["arm"] for s in steps] == list(MODES)
        for s in steps[1:]:
            assert all(s[k] == steps[0][k] for k in ("input", "output", "starting_positions"))
            assert all(s["counters"][k] == steps[0]["counters"][k] for k in WORK)
        assert steps[1]["h2d_bytes"] == steps[2]["h2d_bytes"]
    return result


def test_dma(here, build):
    binary = here / "retained-dma-test.native"
    assert sha(binary) == build["dma_test_binary_sha256"]
    # Instabox uploads can normalize executable modes; this sealed native payload
    # must be executable just like the serving binary.
    binary.chmod(binary.stat().st_mode | 0o100)
    result = subprocess.run([str(binary), "--ignored", "--exact", DMA_TEST, "--test-threads=1"],
                            text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    assert f"test {DMA_TEST} ... ok" in result.stdout and "1 passed; 0 failed" in result.stdout
    return dict(binary_sha256=build["dma_test_binary_sha256"], test=DMA_TEST, output=result.stdout)


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    previous, protocol = read(here / "pinned-result.json"), read(here / "armed.json")
    base = read(here / "parent-result.json")["arms"]["q8"]
    build = read(here / "cache-build.json")
    assert previous["phase"] == "complete" and previous["measured_quality_preserved"]
    assert previous["checkpoint"] == common["checkpoint"] and previous["gpu"] == common["gpu"]
    parent_build = read(here / "parent-build.json")
    assert parent_build["parent_commit"] == previous["build"]["native_commit"]
    assert build["parent_commit"] == parent_build["native_commit"] and build["baseline_binary_sha256"] == parent_build["binary_sha256"]
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    verified_grants(here, members, 2304, joint=True)
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    indexed = {m["case"]: m for m in members}
    members = [dict(indexed[k], context=c) for k, c in zip(protocol["cases"], contexts, strict=True)]
    assert contexts == [262144, 820, 820, 820] and sum(len(m["tokens"]) for m in members) == 795
    ids = base["rounds"][0]["generated_ids"]
    forced = read(here / "serving-reference.json")["control_ids"]
    grants = [[[i, 0, len(m["tokens"])] for i, m in enumerate(members)]]
    residual = read(here / "residual-result.json")
    assert residual["checkpoint"] == previous["checkpoint"] and residual["quality"]["eight"]["measured_quality_preserved"]
    rules = residual["rules"]
    assert len(rules["eight"]) == 8 and rules["eight"][:6] == rules["six"] == previous["projection_rules"]
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    path = out / "c4-grouped-retained.json"
    data = dict(phase="loading", checkpoint=common["checkpoint"], gpu=common["gpu"], cache="q8", concurrency=4,
                package_sha256=common["package_sha256"], build=build, directory=dest.name, timed_pairs=PAIRS,
                previous_sha256=sha(here / "pinned-result.json"), residual_sha256=sha(here / "residual-result.json"),
                projection_rules=rules, trials={})
    data["dma_check"] = test_dma(here, build)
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
            options = old.Options(proc, 64, "overlap_gather", True, 0)
            clients = {arm: Admission(DecodeOptions(options, arm), "visit_retained_wave", segmented_uploads=False,
                                      projection_rules=rules["six" if arm == "six" else "eight"]) for arm in MODES}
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

            control = differences(heads("six"), heads("six"))
            assert len(control) == 28 and all(v["sha256"] == base["heads"][k]["sha256"] for k, v in control.items())
            base_answers = previous["trial"]["answer_grades"]["cases"]
            assert grades("six")["cases"] == base_answers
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
                diffs = differences(heads("six"), heads(arm))
                exact = {k for k, d in diffs.items() if d["fp32_exact"]}
                answers = grades(arm)
                rounds = [r for trial in data["trials"].values() for r in trial["rounds"] if r["arm"] == arm]
                paths = all(r["generated_ids"] == ids for r in rounds)
                data["quality"][arm] = dict(heads=diffs, exact_heads=len(exact), uncertain_heads=len(uncertain),
                    exact_uncertain_heads=len(exact & uncertain), answer_grades=answers, exact_http_paths=paths,
                    measured_quality_preserved=len(exact) == 28 and answers["cases"] == base_answers and paths)
            data["phase"] = "profiling"
            save(path, data)
            windows = []
            if all(v["exact_http_paths"] for v in data["quality"].values()):
                recorded = data["trials"]["eight"]["rounds"][0]["decode_profile"]
                windows = transfer_trace.capture(proc, dest, sched, clients, members, ids, recorded,
                                                 arms=tuple(MODES), positions=(34, 36))
        if windows:
            activity = transfer_trace.activity_report(dest, windows)
            data["staging_and_attention"] = price_trace(activity)
            data["activity"] = activity
    save(path, dict(data, phase="complete"))
