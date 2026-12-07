"""Check the eight single-client trace windows against real loopback Layby traffic."""

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check(short, bench, base, shard, output):
    retained = HERE.parent / "c4-deferred-retained"
    sys.path[:0] = [str(p.resolve()) for p in (shard, retained, retained / "cupti", HERE.parent / "kv-c4-k8v5")]
    fixture = load("single_trace_fixture", shard / "check_protocol.py")

    def extension(here, out, common, pipe, sched, step, old, panel, heads, ready, _):
        helpers = sys.modules["serving_helpers"]
        sys.modules["extent_layout"] = SimpleNamespace(layout=None)
        scaling = load("scaling", HERE.parent / "c4-q8-scaling/focused_serving.py")
        trial = load("solo_trace_driver", HERE / "focused_serving.py")
        protocol = helpers.read(here / "armed.json")
        members = [dict(next(m for m in panel if m["case"] == k), context=c)
                   for k,c in zip(protocol["cases"], protocol["session_contexts"], strict=True)]
        width = protocol["workspace_rows"]
        client = trial.Admission(old.Options(pipe, 64, "overlap_gather", True, 0), "visit_retained_wave", segmented_uploads=False)
        host = sys.modules["host_budget_serving"]
        with patch.object(host, "heldout_http", sys.modules["heldout_http"]), patch.object(helpers, "ROOT", here):
            refs = []
            for member in members:
                case = member["case"]
                scaling.reset(sched, pipe, members[0]["tokens"][0])
                refs.append(scaling.solo_burst(here, out / case, sched, client, step, members, {case:[0]*64}, width, case))
            parent = helpers.read(here / "parent-result.json")
            reference = dict(parent_report_sha256=helpers.sha(here / "parent-result.json"),
                             phase="complete", cache="q8", gpu=parent["gpu"], checkpoint=parent["checkpoint"],
                             build=dict(binary_sha256=helpers.sha(here/"visit-retention.native")),
                             overlay={"checked": True}, solo=refs)
            helpers.save(here / "solo-reference.json", reference)

            @contextmanager
            def layout(here, dest, *unused):
                (dest / "runtime").mkdir()
                yield {}

            @contextmanager
            def native(cfg, loader, model, physical, price, dest, w, contexts):
                assert (dest / "runtime/cache-format").read_text() == "q8" and w == width
                (dest / "trace-start.loaded").touch()
                helpers.save(dest/"ready.json", {"ready":dict(ready,full_kv_format="q8_group32_f16_scale",
                                                             window_kv_format="q8_group32_f16_scale")})
                helpers.save(dest/"overlay-build.json", reference["overlay"])
                yield pipe

            starts, markers = [], []

            def mark(proc, path, number, call):
                assert proc is pipe and 1 <= number <= 8
                markers.append(number)
                return call(), dict(start_ns=100*number, end_ns=100*number+50)

            with (patch.object(trial, "layout", layout), patch.object(scaling, "load_mixed", native),
                  patch.object(trial.transfer_trace, "prepare", return_value=({"verified":True}, {"fixture":"1"})),
                  patch.object(trial.transfer_trace.timing, "activate", lambda *_: starts.append(len(markers))),
                  patch.object(trial.transfer_trace, "mark", mark),
                  patch.object(trial.transfer_trace, "activity_report", lambda _, w: {"steps": w})):
                trial.run(here,out,common,None,None,None,None,{str(width):{}},sched,step,old,members)
                report = helpers.read(out / "c1-trace.json")
                assert report["phase"] == "complete" and starts == [0] and markers == list(range(1,9))
                observed = report["activity"]["steps"]
                assert [(s["case"],s["position"]) for s in observed] == [(r["case"],p) for r in refs for p in (34,60)]
                assert all(not s["differing_reference_counters"] for s in observed)
                refs[0]["steps"][33]["counts"]["expert_upload_bytes"] += 1
                helpers.save(here / "solo-reference.json", reference)
                trial.run(here,out,common,None,None,None,None,{str(width):{}},sched,step,old,members)
                changed = helpers.read(out/"c1-trace.json")["activity"]["steps"]
                assert [s["differing_reference_counters"] for s in changed] == [["expert_upload_bytes"]] + [[]]*7
        helpers.save(output, dict(driver_sha256=helpers.sha(HERE/"focused_serving.py"),
                     scaling_driver_sha256=helpers.sha(HERE.parent/"c4-q8-scaling/focused_serving.py"),
                     replayed_clients=len(refs), replayed_native_steps=len(refs)*63, matched_gpu_markers=len(observed),
                     sampled_positions=[34,60], changed_work_detected=True,
                     scope="Real loopback HTTP and native fixture on Linux CPU; CUDA activity is synthetic in this check."))
    fixture.exercise(short, bench, base, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
