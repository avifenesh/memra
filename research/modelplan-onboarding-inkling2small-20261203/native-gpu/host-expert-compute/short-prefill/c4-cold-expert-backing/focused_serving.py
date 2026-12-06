"""Measure the cold-expert map on the fixed four-user K8/V5 model and native binary."""

from pathlib import Path
import time

from cache_control import POSITIONS, load_mixed
from extent_layout import layout
from gather_affinity import observe_workers
from host_budget_serving import http_burst, process_io
from late_cpu import LateCPU
from placement_trial import snapshot
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha
from visit_serving import Admission, summarize


def reset(sched, proc, token):
    row = sched.event(proc, session=0, tokens=[token], max_tokens=0, stream=False,
                      cold_decode_cache=True, decode_cache=False)
    assert row["event"] == "done" and row["prompt_tokens"] == 1 and row["tokens"] == []
    for slot in range(4):
        sched.reset(proc, slot)


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    protocol, parent = read(here / "armed.json"), read(here / "parent-result.json")
    reference = read(here / "serving-reference.json")
    expected = read(here / "overlay-qualified.json")
    assert parent["phase"] == "complete" and parent["protocol_sha256"] == sha(here / "armed.json")
    assert parent["gpu"] == common["gpu"] and parent["checkpoint"] == common["checkpoint"] == expected["checkpoint"]
    assert parent["build"]["binary_sha256"] == sha(here / "visit-retention.native")
    assert sha(here / "expert-policy.json") == parent["policy_sha256"] == reference["policy_sha256"]
    verified_grants(here, members, 2304, joint=True)
    db = {m["case"]:m for m in members}
    contexts, width = protocol["session_contexts"], protocol["workspace_rows"]
    members = [dict(db[k], context=n) for k,n in zip(protocol["cases"], contexts, strict=True)]
    assert len(members) == parent["concurrency"] == 4 and sum(len(m["tokens"]) for m in members) == 795
    control = parent["arms"]["k8v5"]
    golden_ids = control["rounds"][0]["generated_ids"]
    forced = {m["case"]:reference["control_ids"][m["case"]] for m in members}
    grants = [[[i, 0, len(m["tokens"])] for i,m in enumerate(members)]]
    report = out / "c4-cold-experts.json"
    dest = out / f"model-{time.time_ns()}"
    dest.mkdir()
    data = dict(package_sha256=common["package_sha256"], parent_package_sha256=parent["package_sha256"],
                parent_report_sha256=sha(here / "parent-result.json"), gpu=common["gpu"], checkpoint=common["checkpoint"],
                build=parent["build"], expert_policy_sha256=parent["policy_sha256"], disk_policy_sha256=expected["policy_sha256"],
                concurrency=4, cache="k8v5", directory=dest.name, phase="loading", rounds=[])
    save(report, data)
    with layout(here, dest, engine, loader, model) as physical:
        with load_mixed(cfg, loader, model, physical, prices[str(width)], dest, width, contexts) as proc:
            assert sha(Path("/proc") / str(proc.pid) / "exe") == data["build"]["binary_sha256"]
            ready = read(dest / "ready.json")["ready"]
            for key in ("session_contexts", "session_state_bytes", "full_kv_format", "window_kv_format", "fixed_experts",
                        "expert_preload_bytes", "shared_expert_upload_bytes", "normalization_workspace_bytes", "expert_codebook"):
                assert ready[key] == control["ready"][key], key
            data["overlay"] = read(dest / "overlay-build.json")
            assert data["overlay"]["shard_sha256"] == expected["shard_sha256"]
            maps = (Path("/proc") / str(proc.pid) / "maps").read_text()
            assert str(dest / "complete-expert-overlay/experts.safetensors") in maps
            client = Admission(old.Options(proc, 64, "overlap_gather", True, 0), "visit_retained_wave", segmented_uploads=False)
            workers = snapshot(proc.pid)
            observer = observe_workers(proc.pid, workers)
            reset(sched, proc, members[0]["tokens"][0])
            data["phase"] = "quality"
            save(report, data)
            heads, _ = quality(client, sched, members, grants, forced, positions=POSITIONS)
            hashes = {k:v["sha256"] for k,v in differences(heads, heads).items()}
            assert hashes.keys() == control["heads"].keys() and len(hashes) == 28
            data["heads"] = hashes
            data["exact_heads"] = sum(v == control["heads"][k]["sha256"] for k,v in hashes.items())
            for i, label in enumerate(("warm", "timed-0", "timed-1")):
                reset(sched, proc, members[0]["tokens"][0])
                folder = dest / label
                data["phase"] = label
                save(report, data)
                before = process_io(proc.pid)
                late = LateCPU(proc.pid, workers, users=4, prefix=34, output=64)
                row = http_burst(here, folder, dict(arm="cold-experts", profile_gather=True), late.scheduler(sched),
                                 client, step, members, golden_ids, width, 64, observe_prompt=observer)
                after = process_io(proc.pid)
                summary = summarize(row, members, output_tokens=64, prefix_tokens=34)
                assert row["physical_slots"] == summary["peak_clients"] == 4
                observed = {k:v["ids"] for k,v in row["users"].items()}
                if i:
                    assert len(observed) == 4 and summary["full_width_continuation_steps"] == 30
                    summary.update(generated_ids=observed, ids_match_control=observed == golden_ids,
                                   late_cpu=late.result(30), io_delta={k:after[k]-before[k] for k in before},
                                   workload_sha256=sha(folder / "http-workload.json"))
                    data["rounds"].append(summary)
                    save(report, data)
            data["quality_preserved"] = data["exact_heads"] == 28 and all(r["ids_match_control"] for r in data["rounds"])
    save(report, dict(data, phase="complete"))
