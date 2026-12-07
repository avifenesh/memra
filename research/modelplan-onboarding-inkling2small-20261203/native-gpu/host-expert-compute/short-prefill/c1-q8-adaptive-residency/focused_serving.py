"""Measure the same single-user admission under fixed and expanded expert placements."""

from pathlib import Path
from statistics import median
import ctypes
import mmap
import os
from array import array
import base64
import gzip
import json
from hashlib import sha256
import time
import numpy as np
import projection_control as solo
from solo_decay_admission import DecayedAdmission
from serving_helpers import read, save, sha
from placement_receipt import verify, archive

ORDER = ("control", "expanded", "control")
ROUNDS = ((0,), (1, 2), (3,))


class RouteAdmission(DecayedAdmission):
    def write(self, line):
        request = json.loads(line)
        if (
            request.get("append") is True
            and len(request.get("tokens", [])) == 1
            and request.get("max_tokens") == 1
        ):
            request["capture_expert_routes"] = True
        return super().write(json.dumps(request))


def capture_routes(
    here, dest, sched, proc, options, setting, step, members, refs, width
):
    client = RouteAdmission(options, setting["decay"], segmented=setting["segmented"])
    records = {}
    for ref in refs:
        name = ref["case"]
        routes = array("H")
        solo.scaling.reset(sched, proc, members[0]["tokens"][0])

        def measured(client, slot, tokens, append, emit):
            value = step(client, slot, tokens, append, emit)
            selected = sorted(value[2]["expert_routes"])
            assert [layer for layer, _ in selected] == list(range(48))
            for _, ids in selected:
                assert (
                    len(set(ids)) == len(ids) == 8 and min(ids) >= 0 and max(ids) < 384
                )
                routes.extend(ids)
            return value

        case = solo.scaling.solo_burst(
            here,
            dest / ("routes-" + name),
            sched,
            client,
            measured,
            members,
            {name: ref["generated_ids"]},
            width,
            name,
        )
        assert len(routes) == 63 * 48 * 8
        data = routes.tobytes()
        records[name] = dict(
            sha256=sha256(data).hexdigest(),
            ids_gzip_b64=base64.b64encode(gzip.compress(data, mtime=0)).decode("ascii"),
            generated_ids=case["generated_ids"],
            native_steps=[
                dict(slot=s["slot"], position=s["position"], counts=s["counts"])
                for s in case["steps"]
            ],
        )
    return records


def memory_kib(pid):
    def fields(path, names):
        entries = [line.split() for line in path.read_text().splitlines()]
        return {
            parts[0][:-1]: int(parts[1]) for parts in entries if parts[0][:-1] in names
        }

    return dict(
        host=fields(Path("/proc/meminfo"), {"MemAvailable", "Shmem", "SwapFree"}),
        engine=fields(
            Path("/proc") / str(pid) / "status",
            {"VmRSS", "VmHWM", "RssAnon", "RssFile"},
        ),
    )


def backing_sample(pid, shard):
    begin = time.monotonic_ns()
    directory = Path("/proc") / str(pid)
    fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
    io = dict(line.split(": ") for line in (directory / "io").read_text().splitlines())
    counters = dict(
        minor_faults=int(fields[7]),
        major_faults=int(fields[9]),
        user_ticks=int(fields[11]),
        system_ticks=int(fields[12]),
    )
    if "read_bytes" in io:
        counters["storage_read_bytes"] = int(io["read_bytes"])
    size = shard.stat().st_size
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    resident = None
    libc = ctypes.CDLL(None, use_errno=True)
    error = None
    with (
        shard.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapping,
    ):
        vector = (ctypes.c_ubyte * pages)()
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        if libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), vector) == 0:
            resident = (
                bytes(vector).translate(bytes(i & 1 for i in range(256))).count(b"\x01")
            )
        else:
            error = os.strerror(ctypes.get_errno())
    return dict(
        counters=counters,
        overlay_file_bytes=size,
        overlay_pages=pages,
        resident_pages=resident,
        mincore_error=error,
        elapsed_ms=(time.monotonic_ns() - begin) / 1e6,
    )


def inputs(here, dest, expanded):
    if not expanded:
        return here
    view = dest / "loader-inputs"
    view.mkdir()
    aliases = {
        "expert-policy.json": "candidate-policy.json",
        "staged-placement.json": "disk-placement.json",
        "extent-stages.json": "disk-stages.json",
        "trained-weights.json": "disk-selection.json",
        "overlay-qualified.json": "disk-qualified.json",
    }
    for name in (
        *aliases,
        "visit-retention.native",
        "extent-launcher",
        "host-budget-launcher",
        "expert-ranges.npz",
    ):
        (view / name).symlink_to((here / aliases.get(name, name)).resolve(strict=True))
    return view


def identity(here, selected, expanded):
    proof, policy, stages = (
        read(here / "disk-check.json"),
        read(selected / "expert-policy.json"),
        read(selected / "extent-stages.json"),
    )
    plan = read(selected / "staged-placement.json")
    assert (
        sha(selected / "staged-placement.json")
        == stages["placement_sha256"]
        == proof[
            "candidate_placement_sha256" if expanded else "source_placement_sha256"
        ]
    )
    assert (
        plan["device_resident_ids"] == policy["device_resident_ids"]
        and plan["revision"] == proof["checkpoint"] == stages["checkpoint"]
    )
    if expanded:
        assert (
            sha(selected / "expert-policy.json") == proof["native_policy_sha256"]
            and sha(selected / "extent-stages.json") == proof["candidate_stages_sha256"]
        )
        qualification = read(selected / "overlay-qualified.json")
        assert (
            qualification["policy_sha256"]
            == proof["selection_sha256"]
            == sha(selected / "trained-weights.json")
        )
        assert (
            qualification["native_checker_sha256"]
            == proof["expected_native_checker_sha256"]
            and qualification["native_bound_experts"]
            == proof["file_overlay_experts"]
            == proof["previously_verified_experts"] + proof["extra_slots"]
        )
        assert (
            qualification["checked_weights_bytes"]
            == qualification["payload_bytes"]
            == proof["expected_overlay_payload_bytes"]
        )
        assert (
            qualification["rejected_resealed_donor_corruption"]
            and proof["host_tmpfs_increment_bytes"]
            == proof["device_wave_tmpfs_change_bytes"]
            == 0
        )
    return dict(
        fixed_experts=sum(map(len, policy["device_resident_ids"])),
        base_cache_bytes=plan["base_decode_slot_bytes"],
        tiers=[
            sum(v)
            for v in (
                policy["decode_cache_slots"],
                *policy["borrowed_decode_cache_slots"],
            )
        ],
        policy_sha256=sha(selected / "expert-policy.json"),
        placement_sha256=stages["placement_sha256"],
        checkpoint=plan["revision"],
        sparse_wave_bytes=stages["page_bytes"],
        file_experts=read(selected / "overlay-qualified.json")["count"],
    )


def run(
    here, out, common, engine, cfg, loader, model, prices, sched, step, old, members
):
    setting, reference, protocol = (
        read(here / "control-setting.json"),
        read(here / "solo-reference.json"),
        read(here / "armed.json"),
    )
    expected = read(here / "serving-control.json")
    assert (
        sha(here / "serving-control.json") == setting["control_report_sha256"]
        and expected["quality"]["measured_quality_preserved"]
    )
    assert (
        common["checkpoint"] == reference["checkpoint"] == expected["checkpoint"]
        and common["gpu"] == expected["gpu"]
    )
    refs, contexts, width = (
        reference["solo"][:4],
        protocol["session_contexts"],
        protocol["workspace_rows"],
    )
    index = {m["case"]: m for m in members}
    cases = [r["case"] for r in refs]
    assert cases == protocol["cases"] and max(contexts) == 262144
    members = [dict(index[c], context=n) for c, n in zip(cases, contexts, strict=True)]
    forced = read(here / "serving-reference.json")["control_ids"]
    heavy = lambda r: [
        r["steps"][p - 1]["counts"]["expert_upload_bytes"] for p in solo.solo.MARKERS
    ]
    marked = (
        max(refs, key=lambda r: max(heavy(r))),
        min(refs, key=lambda r: min(heavy(r))),
    )
    assert marked[0]["case"] != marked[1]["case"]
    path = out / "placement-run.json"
    report = dict(
        package_sha256=common["package_sha256"],
        checkpoint=common["checkpoint"],
        gpu=common["gpu"],
        setting=setting,
        loads=[],
        cases=cases,
        native_sha256=sha(here / "visit-retention.native"),
        expected_heads={
            k: v["sha256"] for k, v in expected["quality"]["heads"].items()
        },
        expected_grades=expected["quality"]["grades"]["tuned"],
    )
    if path.exists():
        previous = read(path)
        assert all(previous[k] == v for k, v in report.items() if k != "loads")
        report["loads"] = previous["loads"]
    for order, arm in enumerate(ORDER):
        if order < len(report["loads"]):
            assert report["loads"][order]["arm"] == arm
            continue
        dest = out / f"model-{time.time_ns()}"
        dest.mkdir()
        selected = inputs(here, dest, arm == "expanded")
        layout_id = identity(here, selected, arm == "expanded")
        item = dict(arm=arm, directory=dest.name, placement=layout_id, rounds=[])
        save(
            path, dict(report, phase="loading", active_order=order, directory=dest.name)
        )
        with solo.layout(selected, dest, engine, loader, model) as physical:
            (dest / "runtime/cache-format").write_text("q8")
            probe, env = solo.transfer_trace.prepare(here, dest)
            assert probe["verified"]
            windows = []
            with solo.transfer_trace.loaded(
                solo.scaling.load_mixed(
                    cfg,
                    loader,
                    model,
                    physical,
                    prices[str(width)],
                    dest,
                    width,
                    contexts,
                ),
                env,
            ) as proc:
                ready = read(dest / "ready.json")["ready"]
                overlay = read(dest / "overlay-build.json")
                required = read(selected / "overlay-qualified.json")
                assert (
                    sha(Path("/proc") / str(proc.pid) / "exe")
                    == report["native_sha256"]
                    and ready["session_contexts"] == contexts
                )
                assert (
                    ready["full_kv_format"]
                    == ready["window_kv_format"]
                    == "q8_group32_f16_scale"
                )
                assert (
                    ready["fixed_experts"] == layout_id["fixed_experts"]
                    and ready["decode_cache_bytes"]
                    == physical["base_decode_slot_bytes"]
                    == layout_id["base_cache_bytes"]
                )
                assert all(
                    overlay[k] == required[k]
                    for k in (
                        "count",
                        "planes",
                        "payload_bytes",
                        "backing_file_bytes",
                        "shard_sha256",
                    )
                )
                item.update(
                    ready=ready,
                    overlay=overlay,
                    memory_after_load_kib=memory_kib(proc.pid),
                    late_tiers={},
                )
                options = old.Options(proc, 64, "overlap_gather", True, 0)
                client = DecayedAdmission(
                    options,
                    setting["decay"],
                    segmented=setting["segmented"],
                )

                def burst(tag, ref, trace=False):
                    solo.scaling.reset(sched, proc, members[0]["tokens"][0])
                    case = ref["case"]
                    function = (
                        solo.solo.traced_step(proc, dest, step, ref, arm, windows)
                        if trace
                        else step
                    )
                    if trace:
                        marked_function = function
                        count = 0

                        def inspect_tier(*args):
                            nonlocal count
                            value = marked_function(*args)
                            count += 1
                            if count in (33, 63):
                                state = sched.event(proc, memory_state=True)
                                assert state["event"] == "memory_state"
                                tier = setting["borrowed_tier_bytes"].index(
                                    state["borrowed_decode_bytes"]
                                )
                                item["late_tiers"].setdefault(case, []).append(
                                    dict(
                                        tier=tier,
                                        slots=layout_id["tiers"][tier],
                                        borrowed_bytes=state["borrowed_decode_bytes"],
                                    )
                                )
                            return value

                        function = inspect_tier
                    return solo.scaling.solo_burst(
                        here,
                        dest / f"{tag}-{case}",
                        sched,
                        client,
                        function,
                        members,
                        {case: ref["generated_ids"]},
                        width,
                        case,
                    )

                burst("warm", refs[0])
                save(
                    path,
                    dict(
                        report, phase="timing", active_order=order, directory=dest.name
                    ),
                )
                for index in ROUNDS[order]:
                    backing = dest / "complete-expert-overlay/experts.safetensors"
                    before = backing_sample(proc.pid, backing)
                    rows = [
                        burst(str(index), r)
                        for r in (refs if index < 2 else reversed(refs))
                    ]
                    item["rounds"].append(
                        dict(
                            index=index,
                            cases=rows,
                            tok_s=120 / sum(r["late_seconds"] for r in rows),
                            median_ttft_s=median(r["ttft_s"] for r in rows),
                            backing_before=before,
                            backing_after=backing_sample(proc.pid, backing),
                        )
                    )
                save(
                    path,
                    dict(
                        report, phase="quality", active_order=order, directory=dest.name
                    ),
                )
                heads = solo.solo.forced_heads(sched, client, members, refs, forced)
                item["heads"] = {
                    k: v["sha256"] for k, v in solo.differences(heads, heads).items()
                }
                item["uncertain_heads"] = sorted(
                    k
                    for k, v in heads.items()
                    if 1 / np.exp(v.astype(np.float64) - v.max()).sum() <= 0.9
                )
                solo.scaling.reset(sched, proc, members[0]["tokens"][0])
                grades = dest / "grades"
                grades.mkdir()
                item["grades"] = solo.natural_grades(
                    here,
                    grades,
                    model,
                    protocol,
                    client,
                    solo.solo.SoloAnswers(sched),
                    members,
                    contexts[:1],
                )
                if all(
                    r["ids_match_control"]
                    for rnd in item["rounds"]
                    for r in rnd["cases"]
                ):
                    item["captured_routes"] = capture_routes(
                        here,
                        dest,
                        sched,
                        proc,
                        options,
                        setting,
                        step,
                        members,
                        refs,
                        width,
                    )
                    save(
                        path,
                        dict(
                            report,
                            phase="profiling",
                            active_order=order,
                            directory=dest.name,
                        ),
                    )
                    for ref in marked:
                        burst("trace", ref, True)
                item["memory_after_measurement_kib"] = memory_kib(proc.pid)
            item["activity"] = (
                solo.transfer_trace.activity_report(dest, windows) if windows else None
            )
        report["loads"].append(item)
        save(path, dict(report, phase="loaded"))
    report["phase"] = "complete"
    save(path, report)
    receipt = verify(out)
    archive(out)
    save(out / "placement-result.json", dict(phase="complete", **receipt))
