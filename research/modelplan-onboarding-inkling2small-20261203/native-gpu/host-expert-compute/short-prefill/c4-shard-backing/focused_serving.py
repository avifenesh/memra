"""Measure checkpoint shard backing with four HTTP clients and pinned K8/V5 cache precision."""

from pathlib import Path
import os
import time

from cache_control import POSITIONS, load_mixed
from device_preload import use_device_packs
from gather_affinity import observe_workers
from host_budget_serving import http_burst, layout, process_io
from late_cpu import LateCPU
from placement_trial import snapshot
from quality_helpers import differences, quality
from scheduled_serving import verified_grants
from serving_helpers import read, save, sha
from visit_serving import Admission, summarize


def reset_experts(sched, proc, token):
    event = sched.event(
        proc,
        session=0,
        tokens=[token],
        max_tokens=0,
        stream=False,
        cold_decode_cache=True,
        decode_cache=False,
    )
    assert (
        event["event"] == "done"
        and event["tokens"] == []
        and event["prompt_tokens"] == 1
    )
    sched.reset(proc, 0)


def paired(rounds):
    assert [r["arm"] for r in rounds] == [
        "control",
        "candidate",
        "candidate",
        "control",
    ]
    assert len({r["workload_sha256"] for r in rounds}) == 1
    return [
        dict(
            decode_speedup=b["continuation_aggregate_tok_s"]
            / a["continuation_aggregate_tok_s"],
            per_user_speedup=b["continuation_median_tok_s_user"]
            / a["continuation_median_tok_s_user"],
            median_ttft_speedup=a["ttft_p50_s"] / b["ttft_p50_s"],
            p95_ttft_speedup=a["ttft_p95_s"] / b["ttft_p95_s"],
            gather_prepare_ratio=b["continuation_native_gather"]["gathered_prepare_ns"][
                "sum"
            ]
            / a["continuation_native_gather"]["gathered_prepare_ns"]["sum"],
        )
        for a, b in ((rounds[0], rounds[1]), (rounds[3], rounds[2]))
    ]


def profile_loaded_gathers(here, model, common, policy, backed_files):
    from host_gather_profile import measure

    fixture = read(here / "decode-gather-fixture.json")
    library = here / "host-gather.so"
    assert (
        fixture["checkpoint"] == common["checkpoint"]
        and fixture["policy_sha256"] == policy
    )
    assert sha(here / "host_gather_profile.py") == fixture["method_sha256"]
    assert sha(library) == fixture["library_sha256"]
    four = list(common["gather_cpus"])
    extra = sorted(os.sched_getaffinity(0) - set(four) - set(common["expert_cpus"]))[:4]
    cpus = four + extra
    result = {}
    for name, group in fixture["by_file"].items():
        mapped_from_disk = (
            model.MODEL / name
        ).stat().st_dev != model.MODEL.stat().st_dev
        assert mapped_from_disk == (name in backed_files)
        measured = measure(library, model.MODEL, group["sample"], cpus)
        assert (
            measured["sample"] == group["sample"]
            and measured["sample_bytes"] == group["sample_bytes"]
        )
        result[name] = dict(
            file_backed=mapped_from_disk,
            sample_bytes=measured["sample_bytes"],
            cpu_masks=measured["cpu_masks"],
            totals=measured["totals"],
            blocks=measured["blocks"],
            payloads_verified=measured["payloads_verified_before_and_after"],
        )
    return result


def run(
    here, out, common, engine, cfg, loader, model, prices, sched, step, old, members
):
    parent = read(here / "parent-result.json")
    protocol = read(here / "armed.json")
    proof = read(here / "physical-verification.json")
    device_plan = read(here / "device-preload-plan.json")
    assert device_plan["checkpoint"] == proof["checkpoint"]
    assert device_plan["policy_sha256"] == proof["policy_sha256"]
    ref = read(here / "serving-reference.json")
    assert parent["phase"] == "complete" and parent["protocol_sha256"] == sha(
        here / "armed.json"
    )
    assert (
        parent["checkpoint"] == proof["checkpoint"] == common["checkpoint"]
        and parent["gpu"] == common["gpu"]
    )
    assert (
        parent["placement_sha256"] == proof["original_placement_sha256"]
        and parent["policy_sha256"] == proof["policy_sha256"] == ref["policy_sha256"]
    )
    assert parent["build"]["binary_sha256"] == sha(here / "visit-retention.native")
    verified_grants(here, members, 2304, joint=True)
    indexed = {m["case"]: m for m in members}
    contexts = protocol["session_contexts"]
    width = protocol["workspace_rows"]
    members = [
        dict(indexed[k], context=n)
        for k, n in zip(protocol["cases"], contexts, strict=True)
    ]
    assert (
        len(members) == parent["concurrency"] == 4
        and sum(len(m["tokens"]) for m in members) == 795
    )
    base = parent["arms"]["k8v5"]
    ids = base["rounds"][0]["generated_ids"]
    forced = {m["case"]: ref["control_ids"][m["case"]] for m in members}
    grants = [[[i, 0, len(m["tokens"])] for i, m in enumerate(members)]]
    path = out / "c4-backing.json"
    init = dict(
        phase="loading",
        package_sha256=common["package_sha256"],
        parent_sha256=parent["package_sha256"],
        native_sha256=parent["build"]["binary_sha256"],
        checkpoint=parent["checkpoint"],
        gpu=parent["gpu"],
        concurrency=4,
        cache="k8v5",
        policy_sha256=proof["policy_sha256"],
        loads=[],
    )
    result = read(path) if path.is_file() else init
    assert all(result[k] == v for k, v in init.items() if k not in ("loads", "phase"))
    for idx, (arm, nrounds) in enumerate(
        (("control", 1), ("candidate", 2), ("control", 1))
    ):
        if idx < len(result["loads"]):
            assert (
                result["loads"][idx]["arm"] == arm
                and len(result["loads"][idx]["rounds"]) == nrounds
            )
            continue
        result.update(phase="loading", active=arm, active_load=idx)
        save(path, result)
        dest = out / f"{idx}-{arm}-{time.time_ns()}"
        dest.mkdir()
        layout_arm = "control" if arm == "control" else "budget"
        selected = proof["arms"][arm]
        with layout(
            here, dest, layout_arm, engine, loader, model, "host-budget-long"
        ) as (spec, _):
            assert spec["required_file_backing"] == selected["files"]
            assert (
                read(dest / "runtime/selection.json")["placement_sha256"]
                == selected["placement_sha256"]
            )
            (dest / "runtime/cache-format").write_text("k8v5")
            with (
                use_device_packs(
                    model, here.parent / "device-weight-cache", device_plan, workers=2
                ) as preload,
                load_mixed(
                    cfg, loader, model, spec, prices[str(width)], dest, width, contexts
                ) as proc,
            ):
                save(dest / "device-preload.json", preload)
                assert (
                    sha(Path("/proc") / str(proc.pid) / "exe")
                    == result["native_sha256"]
                )
                ready = read(dest / "ready.json")["ready"]
                backing = read(dest / "weight-backing.json")
                assert (
                    sorted(r["file"] for r in backing["bindings"]) == selected["files"]
                )
                for k in (
                    "session_contexts",
                    "session_state_bytes",
                    "full_kv_format",
                    "window_kv_format",
                    "fixed_experts",
                    "expert_preload_bytes",
                    "shared_expert_upload_bytes",
                    "normalization_workspace_bytes",
                    "expert_codebook",
                ):
                    assert ready[k] == base["ready"][k], k
                client = Admission(
                    old.Options(proc, 64, "overlap_gather", True, 0),
                    "visit_retained_wave",
                    segmented_uploads=False,
                )
                root_token = members[0]["tokens"][0]
                reset_experts(sched, proc, root_token)
                result["phase"] = "quality"
                save(path, result)
                heads, _ = quality(
                    client, sched, members, grants, forced, positions=POSITIONS
                )
                hashed = {k: v["sha256"] for k, v in differences(heads, heads).items()}
                assert len(hashed) == len(base["heads"]) == 28
                exact = sum(
                    value == base["heads"][k]["sha256"] for k, value in hashed.items()
                )
                measured = []
                workers = snapshot(proc.pid)
                observer = observe_workers(proc.pid, workers)
                for i in range(nrounds + 1):
                    reset_experts(sched, proc, root_token)
                    for slot in range(4):
                        sched.reset(client, slot)
                    result["phase"] = "warmup" if i == 0 else "measurement"
                    save(path, result)
                    folder = dest / f"burst-{i}"
                    before = process_io(proc.pid)
                    late = LateCPU(proc.pid, workers, users=4, prefix=34, output=64)
                    row = http_burst(
                        here,
                        folder,
                        dict(arm=arm, profile_gather=True),
                        late.scheduler(sched),
                        client,
                        step,
                        members,
                        ids,
                        width,
                        64,
                        observe_prompt=observer,
                    )
                    after = process_io(proc.pid)
                    summary = summarize(
                        row, members, output_tokens=64, prefix_tokens=34
                    )
                    assert row["physical_slots"] == summary["peak_clients"] == 4
                    if i:
                        summary.update(
                            arm=arm,
                            late_cpu=late.result(
                                summary["full_width_continuation_steps"]
                            ),
                            workload_sha256=sha(folder / "http-workload.json"),
                            io_delta={k: after[k] - v for k, v in before.items()},
                            generated_ids={
                                k: u["ids"] for k, u in row["users"].items()
                            },
                            prompt_profile=[
                                dict(
                                    counters=g["native_counters"],
                                    cpu=g["native_process_profile"],
                                )
                                for g in row["grants"]
                            ],
                        )
                        measured.append(summary)
                save(dest / "measured-rounds.json", measured)
                result["phase"] = "cpu_profile"
                save(path, result)
                gather_profiles = profile_loaded_gathers(
                    here, model, common, proof["policy_sha256"], selected["files"]
                )
                result["loads"].append(
                    dict(
                        arm=arm,
                        files=selected["files"],
                        rounds=measured,
                        placement_sha256=selected["placement_sha256"],
                        device_preload=preload,
                        decode_gather_profiles=gather_profiles,
                        heads=hashed,
                        exact_heads=exact,
                        host_transfer_sha256=sha(dest / "host-transfer.json"),
                        actual_backing=backing,
                    )
                )
                save(path, result)
    rounds = [r for load in result["loads"] for r in load["rounds"]]
    result["rounds"] = rounds
    result["quality_preserved"] = all(
        l["exact_heads"] == 28 for l in result["loads"]
    ) and all(r["generated_ids"] == ids for r in rounds)
    result["full_width"] = all(r["full_width_continuation_steps"] == 30 for r in rounds)
    result["pairs"] = (
        paired(rounds)
        if result["full_width"]
        and all(
            r.get("continuation_native_gather", {})
            .get("gathered_prepare_ns", {})
            .get("sum", 0)
            > 0
            for r in rounds
        )
        else []
    )
    result.update(phase="complete")
    save(path, result)
