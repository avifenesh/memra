"""Price joint expert reuse and gate/up fusion against the pinned four-user winner."""

import json
from pathlib import Path
import time
from collections import defaultdict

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


# (grouped_expert_products, mapped_gate_up)
MODES = {"separate": (False, False), "fused": (False, True),
         "grouped": (True, False), "both": (True, True)}
PAIRS = (("separate", "fused"), ("separate", "grouped"), ("grouped", "both"))
WORK = ("expert_cache_hits", "expert_cache_misses", "expert_upload_bytes", "expert_upload_calls",
        "deferred_retained_bytes", "pinned_retained_bytes", "pinned_retained_fills", "gathered_upload_bytes")


class ProductOptions:
    def __init__(self, native, arm):
        self.native = native
        self.proc = native.proc
        self.stdin = self
        self.arm = arm

    def write(self, line):
        request = json.loads(line)
        if request.get("decode_sessions"):
            request["expert_wave_transfer"] = "overlap_gather_pinned_retained"
            request["grouped_expert_products"], request["mapped_gate_up"] = MODES[self.arm]
        return self.native.stdin.write(json.dumps(request) + "\n")

    def flush(self):
        self.native.stdin.flush()


def validate_rounds(trial, before, after):
    assert [r["arm"] for r in trial["rounds"]] == [before, after, after, before]
    for (i, j), pair in zip(((0, 1), (3, 2)), trial["pairs"], strict=True):
        base, changed = [trial["rounds"][n] for n in (i, j)]
        assert base["full_width_continuation_steps"] == changed["full_width_continuation_steps"] == 30
        for step, a, b in zip(pair["steps"], base["decode_profile"][-30:], changed["decode_profile"][-30:], strict=True):
            assert a["positions"] == b["positions"]
            if step["output_token"] <= pair["wholly_matched_prefix_tokens"] + 1:
                for key in WORK:
                    assert a["counters"][key] == b["counters"][key], key
        for row in (base, changed):
            grouped, fused = MODES[row["arm"]]
            counts = [r["counters"] for r in row["decode_profile"][-30:]]
            assert all(v["pinned_retained_bytes"] > 0 for v in counts)
            assert all(v.get("routed_product_groups", 0) <= v.get("routed_product_pairs", 0) for v in counts)
            assert any(v.get("mapped_gate_up_tiles", 0) for v in counts) == fused
            assert any(v.get("routed_product_groups", 0) for v in counts) == grouped


def price_trace(activity):
    by_position = {}
    for s in activity["steps"]:
        position, arm = s["position"], s["arm"]
        group, fuse = MODES[arm]
        products = {key: [row for row in s["kernels_by_time"] if symbol in row["kernel"]] for key, symbol in (
            ("selected", "selected_product<false"), ("selected_gate_up", "selected_product<true"),
            ("grouped", "routed_group_product<"), ("grouped_gate_up", "routed_gate_up_product<"))}
        counts = {key: sum(row["calls"] for row in rows) for key, rows in products.items()}
        fused_tiles = counts["selected_gate_up"] + counts["grouped_gate_up"]
        assert fused_tiles == s["counters"].get("mapped_gate_up_tiles", 0)
        assert bool(counts["grouped"] + counts["grouped_gate_up"]) == bool(s["counters"].get("routed_product_groups", 0))
        assert fuse or not fused_tiles
        assert group or not (counts["grouped"] + counts["grouped_gate_up"])
        activations = sum(row["calls"] for row in s["kernels_by_time"] if "ink2g_swiglu_kernel<true>" in row["kernel"])
        assert activations > 0 and sum(counts.values()) + fused_tiles == 3 * activations
        summary = dict(calls=counts, tiles=activations, counts=s["counters"], input=s["input"], output=s["output"],
                       starting_positions=s["starting_positions"], wall_ms=s["wall_ms"], device_kernel_ms=s["kernel_ms"],
                       product_ms=sum(row["milliseconds"] for rows in products.values() for row in rows))
        arms = by_position.setdefault(position, {})
        assert arm not in arms
        arms[arm] = summary
    assert set(by_position) == {34, 36}
    for arms in by_position.values():
        assert set(arms) == set(MODES)
        base = arms["separate"]
        for row in arms.values():
            assert all(row[k] == base[k] for k in ("input", "output", "starting_positions", "tiles"))
            assert all(row["counts"][k] == base["counts"][k] for k in WORK)
    return by_position


def product_shapes(activity, file):
    spans = [(step["start_ns"], step["end_ns"]) for step in activity["steps"]]
    summaries = [defaultdict(lambda: [0, 0]) for _ in spans]
    footer = False
    with file.open() as source:
        for line in source:
            assert not footer
            if line.startswith("#"):
                assert line.rstrip() == "# end\tdropped=0\tmalformed=0"
                footer = True
                continue
            columns = line.rstrip().split("\t")
            start, end, nx, ny, nz, bx, by, bz, registers, static, dynamic = map(int, columns[:-1])
            assert end > start and min(nx, ny, nz, registers) > 0 and (bx, by, bz) == (256, 1, 1)
            assert nz in (1, 2) and min(static, dynamic) >= 0
            for i, (first, last) in enumerate(spans):
                if first <= start < last:
                    assert end <= last
                    key = (columns[-1], nx * 16, ny, nz, registers, static, dynamic)
                    measured = summaries[i][key]
                    measured[0] += 1
                    measured[1] += end - start
                    break
    assert footer
    results = []
    for step, groups in zip(activity["steps"], summaries, strict=True):
        expected = [k for k in step["kernels_by_time"] if any(s in k["kernel"] for s in (
            "selected_product<", "routed_group_product<", "routed_gate_up_product<"))]
        assert sum(s[0] for s in groups.values()) == sum(r["calls"] for r in expected)
        assert abs(sum(s[1] for s in groups.values())/1e6 - sum(r["milliseconds"] for r in expected)) < 1e-6
        rows = [dict(symbol=key[0], padded_outputs=key[1], pairs_or_groups=key[2], planes=key[3],
                     registers_per_thread=key[4], static_shared_bytes=key[5], dynamic_shared_bytes=key[6],
                     calls=v[0], milliseconds=v[1]/1e6) for key, v in groups.items()]
        results.append(dict(arm=step["arm"], position=step["position"], shapes=sorted(rows, key=lambda v:-v["milliseconds"])))
    return results


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    previous, protocol = read(here / "pinned-result.json"), read(here / "armed.json")
    base = read(here / "parent-result.json")["arms"]["q8"]
    build = read(here / "cache-build.json")
    assert previous["phase"] == "complete" and previous["measured_quality_preserved"]
    assert previous["checkpoint"] == common["checkpoint"] and previous["gpu"] == common["gpu"]
    assert build["baseline_binary_sha256"] == previous["build"]["binary_sha256"]
    assert build["parent_commit"] == previous["build"]["native_commit"]
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    verified_grants(here, members, 2304, joint=True)
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    indexed = {m["case"]: m for m in members}
    members = [dict(indexed[k], context=c) for k, c in zip(protocol["cases"], contexts, strict=True)]
    assert contexts == [262144, 820, 820, 820] and sum(len(m["tokens"]) for m in members) == 795
    ids = base["rounds"][0]["generated_ids"]
    forced = read(here / "serving-reference.json")["control_ids"]
    grants = [[[i, 0, len(m["tokens"])] for i, m in enumerate(members)]]
    rules = previous["projection_rules"]
    assert len(rules) == 6
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    path = out / "c4-products.json"
    data = dict(phase="loading", checkpoint=common["checkpoint"], gpu=common["gpu"], cache="q8", concurrency=4,
                package_sha256=common["package_sha256"], build=build, directory=dest.name, timed_pairs=PAIRS,
                previous_sha256=sha(here / "pinned-result.json"), projection_rules=rules, trials={})
    save(path, data)
    with layout(here, dest, engine, loader, model) as physical:
        (dest / "runtime/cache-format").write_text("q8")
        probe, env = transfer_trace.prepare(here, dest)
        assert probe["verified"] and env
        env["MEMRA_CUPTI_EXPERT_SHAPES"] = str(dest / "product-shapes.tsv")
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
            clients = {arm: Admission(ProductOptions(options, arm), "visit_retained_wave", segmented_uploads=False,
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

            control = differences(heads("separate"), heads("separate"))
            assert len(control) == 28 and all(v["sha256"] == base["heads"][k]["sha256"] for k, v in control.items())
            base_answers = previous["trial"]["answer_grades"]["cases"]
            assert grades("separate")["cases"] == base_answers
            for before, after in PAIRS:
                folder = dest / f"{before}-to-{after}"
                folder.mkdir()
                measure_projections(here, folder, proc, sched, step, members, ids, width, clients,
                    heads(before), grades(before), observe_workers(proc.pid, workers),
                    lambda: heads(after), lambda: grades(after), publish, arms=(before, after),
                    expected_dispatch=dict.fromkeys(MODES, (384, 48)),
                    late_observer=lambda: LateCPU(proc.pid, workers, users=4, prefix=34, output=64))
                validate_rounds(data["trials"][after], before, after)
            data["quality"] = {}
            uncertain = {k for k, v in base["heads"].items() if v["control_top_probability"] <= 0.9}
            for arm in MODES:
                diffs = differences(heads("separate"), heads(arm))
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
                recorded = data["trials"]["fused"]["rounds"][0]["decode_profile"]
                windows = transfer_trace.capture(proc, dest, sched, clients, members, ids, recorded,
                                                 arms=tuple(MODES), positions=(34, 36))
        if windows:
            activity = transfer_trace.activity_report(dest, windows)
            data["product_comparison"] = price_trace(activity)
            data["product_shapes"] = product_shapes(activity, dest / "product-shapes.tsv")
            data["product_shapes_sha256"] = sha(dest / "product-shapes.tsv")
            data["activity"] = activity
    save(path, dict(data, phase="complete"))
