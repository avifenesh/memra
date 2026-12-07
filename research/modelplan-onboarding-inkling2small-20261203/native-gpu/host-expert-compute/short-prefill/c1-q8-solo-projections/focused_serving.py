"""Measure the selected BF16 projection kernels on identical solo HTTP histories."""

import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import scaling
import solo_upload_trial as solo
import transfer_trace
from cache_control import natural_grades
from extent_layout import layout
from quality_helpers import differences
from serving_helpers import read, save, sha
from visit_serving import Admission


ARMS = ("stock", "tuned")


class ProjectionAdmission(Admission):
    def __init__(self, native, tuned):
        super().__init__(native, "visit_retained_wave", segmented_uploads=False)
        self.tuned = tuned

    def write(self, line):
        request = json.loads(line)
        request["router_shortlist"] = True
        request["solo_bf16_projections"] = self.tuned and request.get("append") is True and len(request.get("tokens", [])) == 1
        return super().write(json.dumps(request))


def quality_result(heads, grades, rounds):
    comparison = differences(*heads)
    probabilities = {k: float(1 / np.exp(v.astype(np.float64) - v.max()).sum()) for k, v in heads[0].items()}
    uncertain = [k for k, p in probabilities.items() if p <= 0.9]
    answers_match = grades[ARMS[0]]["cases"] == grades[ARMS[1]]["cases"]
    ids_match = all(case["ids_match_control"] for rnd in rounds for case in rnd["cases"])
    return dict(heads=comparison, control_top_probability=probabilities, uncertain_heads=len(uncertain),
                exact_uncertain_heads=sum(comparison[k]["fp32_exact"] for k in uncertain),
                grades=grades, exact_answer_paths=answers_match, exact_http_paths=ids_match,
                measured_quality_preserved=all(v["fp32_exact"] for v in comparison.values()) and answers_match and ids_match)


def projection_times(activity):
    rows = {}
    for s in activity["steps"]:
        arm = s["arm"]
        labels = ("ink2g_gemv_bf16_kernel<9, true>", "ink2g_gemv_bf16_kernel<12, true>",
                  "ink2g_solo_bf16_kernel<4, 2>", "ink2g_solo_bf16_kernel<2, 4>")
        shortlist_calls = sum(r["calls"] for r in s["kernels_by_time"] if "inkling_router_topk<" in r["kernel"])
        assert shortlist_calls == 48, (arm, shortlist_calls)
        counts, times = [], []
        for label in labels:
            entries = [row for row in s["kernels_by_time"] if label in row["kernel"]]
            counts.append(sum(row["calls"] for row in entries))
            times.append(sum(row["milliseconds"] for row in entries))
        assert counts == ([97, 48, 0, 0] if arm == "stock" else [9, 48, 40, 48]), (arm, counts)
        key = (s["case"], s["position"])
        pair = rows.setdefault(key, {})
        assert arm in ARMS and arm not in pair
        pair[arm] = dict(projection_ms=sum(times), calls=counts, category_ms=times, kernel_ms=s["kernel_ms"], wall_ms=s["wall_ms"],
                         h2d_ms=s["h2d_ms"], idle_ms=s["idle_ms"], counters=s["counters"],
                         input=s["input"], output=s["output"], starting_positions=s["starting_positions"])
    assert len(rows) == 4
    result = []
    for (case, position), pair in rows.items():
        a, b = (pair[arm] for arm in ARMS)
        assert all(a[k] == b[k] for k in ("input", "starting_positions"))
        result.append(dict(case=case, position=position, arms=pair, projection_saved_ms=a["projection_ms"] - b["projection_ms"],
                           same_output=a["output"] == b["output"], same_expert_work=a["counters"] == b["counters"]))
    return result


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    reference = read(here / "solo-reference.json")
    parent = read(here / "parent-result.json")
    protocol = read(here / "armed.json")
    build = read(here / "cache-build.json")
    assert parent["phase"] == reference["phase"] == "complete" and reference["cache"] == "q8"
    assert reference["parent_report_sha256"] == sha(here / "parent-result.json")
    assert reference["gpu"] == parent["gpu"] == common["gpu"] and reference["checkpoint"] == common["checkpoint"]
    qualified = read(here / "qualified-solo.json")
    assert qualified["reference_sha256"] == sha(here / "solo-reference.json")
    assert qualified["quality"]["measured_quality_preserved"]
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    refs = reference["solo"][:4]
    assert [r["case"] for r in refs] == protocol["cases"]
    indexed = {m["case"]: m for m in members}
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    members = [dict(indexed[r["case"]], context=c) for r, c in zip(refs, contexts, strict=True)]
    traffic = lambda row: [row["steps"][pos - 1]["counts"]["expert_upload_bytes"] for pos in solo.MARKERS]
    chosen = (max(refs, key=lambda r: max(traffic(r))), min(refs, key=lambda r: min(traffic(r))))
    assert chosen[0]["case"] != chosen[1]["case"]
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    path = out / "c1-trace.json"
    report = dict(phase="loading", gpu=common["gpu"], package_sha256=common["package_sha256"],
                  checkpoint=common["checkpoint"], build=build, cache="q8", directory=dest.name,
                  reference_sha256=sha(here / "solo-reference.json"), arms=ARMS, rounds=[])
    save(path, report)
    windows = []
    with layout(here, dest, engine, loader, model) as physical:
        (dest / "runtime/cache-format").write_text("q8")
        probe, env = transfer_trace.prepare(here, dest)
        assert probe["verified"] and env
        load = scaling.load_mixed(cfg, loader, model, physical, prices[str(width)], dest, width, contexts)
        with transfer_trace.loaded(load, env) as proc:
            assert sha(Path("/proc") / str(proc.pid) / "exe") == build["binary_sha256"]
            ready = read(dest / "ready.json")["ready"]
            assert ready["full_kv_format"] == ready["window_kv_format"] == "q8_group32_f16_scale"
            assert ready["session_contexts"] == contexts and read(dest / "overlay-build.json") == reference["overlay"]
            assert (dest / "trace-start.loaded").is_file() and not (dest / "trace-start.active").exists()
            clients = {arm: ProjectionAdmission(old.Options(proc, 64, "overlap_gather", True, 0), arm == "tuned")
                       for arm in ARMS}

            def burst(tag, arm, ref, traced=False):
                scaling.reset(sched, proc, members[0]["tokens"][0])
                fn = solo.traced_step(proc, dest, step, ref, arm, windows) if traced else step
                case = ref["case"]
                return scaling.solo_burst(here, dest / f"{tag}-{arm}-{case}", sched, clients[arm], fn,
                                          members, {case: ref["generated_ids"]}, width, case)

            report["phase"] = "timing"
            save(path, report)
            for arm in ARMS:
                burst("warm", arm, refs[0])
            for i, arm in enumerate((*ARMS, *reversed(ARMS))):
                order = refs if i < 2 else reversed(refs)
                rows = [burst(str(i), arm, r) for r in order]
                report["rounds"].append(dict(arm=arm, cases=rows, late_tok_s=120 / sum(r["late_seconds"] for r in rows),
                                             median_ttft_s=median(r["ttft_s"] for r in rows)))
                save(path, report)
            report["matched_pairs"] = [solo.paired(a, b) for i, j in ((0, 1), (3, 2))
                for a, b in zip(report["rounds"][i]["cases"], report["rounds"][j]["cases"], strict=True)]
            originals = {r["case"]: r for r in refs}
            report["archived_control_checks"] = [solo.paired(originals[r["case"]], r)
                for rnd in report["rounds"] if rnd["arm"] == ARMS[0] for r in rnd["cases"]]
            report["phase"] = "quality"
            save(path, report)
            forced = read(here / "serving-reference.json")["control_ids"]
            heads = [solo.forced_heads(sched, clients[arm], members, refs, forced) for arm in ARMS]
            grades = {}
            for arm in ARMS:
                scaling.reset(sched, proc, members[0]["tokens"][0])
                folder = dest / f"grades-{arm}"
                folder.mkdir()
                grades[arm] = natural_grades(here, folder, model, protocol, clients[arm], solo.SoloAnswers(sched),
                                             members, contexts[:1])
            report["quality"] = quality_result(heads, grades, report["rounds"])
            quality = report["quality"]
            archived = qualified["quality"]
            quality["archived_heads_match"] = ({k: v["sha256"] for k, v in quality["heads"].items()} ==
                                              {k: v["sha256"] for k, v in archived["heads"].items()})
            quality["archived_answers_match"] = grades["tuned"]["cases"] == archived["grades"]["shortlist"]["cases"]
            quality["measured_quality_preserved"] &= quality["archived_heads_match"] and quality["archived_answers_match"]
            report["phase"] = "profiling"
            save(path, report)
            for arm in ARMS:
                for ref in chosen:
                    burst("trace", arm, ref, traced=True)
    report["activity"] = transfer_trace.activity_report(dest, windows)
    report["projection_comparison"] = projection_times(report["activity"])
    save(path, dict(report, phase="complete"))
