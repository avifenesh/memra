"""Trace exact single-user Layby steps on the measured Q8/Q8 cold-expert placement."""

from pathlib import Path
import time

import scaling
import transfer_trace
from extent_layout import layout
from serving_helpers import read, save, sha
from visit_serving import Admission


def trace_case(here, dest, proc, sched, client, step, members, width, reference, windows):
    case = reference["case"]
    ids = reference["generated_ids"]
    captures = (34, 60)
    index = 0

    def traced(client, slot, inputs, append, emit):
        nonlocal index
        index += 1
        assert index < len(ids) and inputs == [ids[index-1]] and append and emit
        expected = reference["steps"][index-1]
        assert slot == reference["slot"] == expected["slot"]
        if index in captures:
            if not windows:
                transfer_trace.timing.activate(proc, dest)
            marker = len(windows) + 1
            value, interval = transfer_trace.mark(proc, dest / "window", marker,
                                                lambda: step(client, slot, inputs, append, emit))
        else:
            value = step(client, slot, inputs, append, emit)
        output, _, event = value
        assert event["starting_position"] == expected["position"] and output == [ids[index]]
        if index in captures:
            counts = {k: event[k] for k in expected["counts"]}
            assert "expert_upload_bytes" in counts
            mismatched = [k for k,v in counts.items() if v != expected["counts"][k]]
            windows.append(dict(interval, marker=marker, arm="default", case=case, position=index,
                                starting_positions=[expected["position"]], input=[[slot, inputs[0]]],
                                output=output, counters=counts, differing_reference_counters=mismatched))
        return value

    row = scaling.solo_burst(here, dest / case, sched, client, traced, members, {case: ids}, width, case)
    assert index == 63 and row["generated_ids"] == ids and row["ids_match_control"]
    return dict(case=case, slot=row["slot"], http_sha256=row["http_result_sha256"],
                reference_http_sha256=reference["http_result_sha256"], sampled_positions=captures)


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    parent, reference = read(here / "parent-result.json"), read(here / "solo-reference.json")
    assert parent["phase"] == reference["phase"] == "complete" and reference["cache"] == "q8"
    assert reference["parent_report_sha256"] == sha(here / "parent-result.json")
    assert reference["gpu"] == parent["gpu"] == common["gpu"] and reference["checkpoint"] == common["checkpoint"]
    assert sha(here / "visit-retention.native") == reference["build"]["binary_sha256"]
    refs = reference["solo"][:4]
    protocol = read(here / "armed.json")
    assert [r["case"] for r in refs] == protocol["cases"]
    by_case = {m["case"]: m for m in members}
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    members = [dict(by_case[r["case"]], context=c) for r,c in zip(refs, contexts, strict=True)]
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    path = out / "c1-trace.json"
    report = dict(phase="loading", checkpoint=common["checkpoint"], gpu=common["gpu"],
                  package_sha256=common["package_sha256"], cache="q8", directory=dest.name,
                  source_sha256=sha(here / "solo-reference.json"), cases=[])
    save(path, report)
    windows = []
    with layout(here, dest, engine, loader, model) as physical:
        (dest / "runtime/cache-format").write_text("q8")
        probe, env = transfer_trace.prepare(here, dest)
        assert probe["verified"] and env, probe
        model_load = scaling.load_mixed(cfg, loader, model, physical, prices[str(width)], dest, width, contexts)
        with transfer_trace.loaded(model_load, env) as proc:
            assert sha(Path("/proc") / str(proc.pid) / "exe") == reference["build"]["binary_sha256"]
            ready = read(dest / "ready.json")["ready"]
            assert ready["full_kv_format"] == ready["window_kv_format"] == "q8_group32_f16_scale"
            assert ready["session_contexts"] == contexts and read(dest / "overlay-build.json") == reference["overlay"]
            assert (dest / "trace-start.loaded").exists() and not (dest / "trace-start.active").exists()
            client = Admission(old.Options(proc, 64, "overlap_gather", True, 0), "visit_retained_wave", segmented_uploads=False)
            for ref in refs:
                scaling.reset(sched, proc, members[0]["tokens"][0])
                report["phase"] = "profiling-" + ref["case"]
                save(path, report)
                report["cases"].append(trace_case(here, dest, proc, sched, client, step, members, width, ref, windows))
    assert len(windows) == 8
    report["activity"] = transfer_trace.activity_report(dest, windows)
    save(path, dict(report, phase="complete"))
