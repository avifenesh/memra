"""Recompute client rates, native traffic, placement geometry and output gates for each load."""

from hashlib import sha256
from array import array
import base64
import gzip
import json
from pathlib import Path
from statistics import mean, median
import tarfile


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def route_footprint(record, setting):
    raw = gzip.decompress(base64.b64decode(record["ids_gzip_b64"], validate=True))
    assert len(raw) == 63 * 48 * 8 * 2 and sha256(raw).hexdigest() == record["sha256"]
    words = array("H")
    words.frombytes(raw)
    types = {
        key: set(map(tuple, setting[key]))
        for key in ("original_file_experts", "donated_file_experts")
    }
    sizes = setting["expert_bytes_by_layer"]
    totals = {key: [] for key in types}
    ever = {key: set() for key in types}
    for grant in range(63):
        ids = set()
        for layer in range(48):
            offset = (grant * 48 + layer) * 8
            ranks = words[offset : offset + 8]
            assert len(set(ranks)) == 8 and max(ranks) < 384
            ids.update((layer, rank) for rank in ranks)
        for key, allowed in types.items():
            selected = ids & allowed
            ever[key].update(selected)
            totals[key].append(sum(sizes[layer] for layer, _ in selected))
    return {
        key: dict(
            unique_experts=len(ever[key]),
            unique_source_bytes=sum(sizes[l] for l, _ in ever[key]),
            mean_late_selected_bytes=mean(totals[key][-30:]),
        )
        for key in types
    }


def input_files(out, report):
    yield Path("placement-run.json")
    for load in report["loads"]:
        folder = Path(load["directory"])
        assert len(folder.parts) == 1 and folder.name.startswith("model-")
        for name in ("ready.json", "overlay-build.json"):
            yield folder / name
        for rnd in load["rounds"]:
            for case in rnd["cases"]:
                name = case["case"]
                assert name in report["cases"] and Path(name).name == name
                for src in ("http-result.json", "http-workload.json", "turns.jsonl"):
                    yield folder / f"{rnd['index']}-{name}" / src


def archive(out):
    files = list(input_files(out, read(out / "placement-run.json")))
    assert len(set(files)) == len(files) == 55
    temp = out / "original-records.pending"
    with tarfile.open(temp, "w:gz") as stream:
        for p in files:
            stream.add(out / p, arcname=str(p), recursive=False)
    temp.replace(out / "original-records.tar.gz")


def verify(out):
    path = out / "placement-run.json"
    report = read(path)
    loads = report["loads"]
    cases = report["cases"]
    assert report["phase"] == "complete" and [l["arm"] for l in loads] == [
        "control",
        "expanded",
        "control",
    ]
    assert len(set(cases)) == 4 and len(report["expected_heads"]) == 28
    base, expanded, repeat = [l["placement"] for l in loads]
    assert (
        base == repeat
        and base["checkpoint"] == expanded["checkpoint"] == report["checkpoint"]
    )
    donors = report["setting"]["donated_file_experts"]
    originals = report["setting"]["original_file_experts"]
    assert len(set(map(tuple, donors))) == len(donors) > 0
    assert set(map(tuple, originals)).isdisjoint(map(tuple, donors))
    assert base["fixed_experts"] - expanded["fixed_experts"] == len(donors) and all(
        b - a == len(donors)
        for a, b in zip(base["tiers"], expanded["tiers"], strict=True)
    )
    assert (
        len(base["tiers"]) == 9
        and base["tiers"][-1] == 426
        and expanded["tiers"][-1] == 426 + len(donors)
    )
    assert base["sparse_wave_bytes"] == expanded["sparse_wave_bytes"] and (
        base["file_experts"],
        expanded["file_experts"],
    ) == (len(originals), len(originals) + len(donors))
    summaries = []
    sources = []
    expected_ids = {}
    workload = {}
    markers = []
    preserved = []
    uncertainty = loads[0]["uncertain_heads"]
    assert (
        len(set(uncertainty)) == 10
        and set(uncertainty) <= report["expected_heads"].keys()
    )
    capture_profiles = []
    for load, expected_indexes in zip(loads, ((0,), (1, 2), (3,)), strict=True):
        arm = load["arm"]
        folder = out / load["directory"]
        ready = load["ready"]
        layout = load["placement"]
        heads = load["heads"]
        grades = load["grades"]
        assert (
            read(folder / "ready.json")["ready"] == ready
            and read(folder / "overlay-build.json") == load["overlay"]
        )
        assert (
            load["overlay"]["count"] == layout["file_experts"]
            and load["overlay"]["planes"] == 12 * layout["file_experts"]
        )
        assert (
            max(ready["session_contexts"]) == 262144
            and ready["session_contexts"] == loads[0]["ready"]["session_contexts"]
        )
        assert ready["session_state_bytes"] == loads[0]["ready"]["session_state_bytes"]
        assert (
            ready["full_kv_format"]
            == ready["window_kv_format"]
            == "q8_group32_f16_scale"
        )
        assert (
            ready["fixed_experts"] == layout["fixed_experts"]
            and ready["decode_cache_bytes"] == layout["base_cache_bytes"]
        )
        assert set(heads) == report["expected_heads"].keys() and set(
            grades["cases"]
        ) == set(cases)
        accurate = (
            heads == report["expected_heads"]
            and load["uncertain_heads"] == uncertainty
            and grades["cases"] == report["expected_grades"]["cases"]
        )
        assert [r["index"] for r in load["rounds"]] == list(expected_indexes)
        for rnd in load["rounds"]:
            idx = rnd["index"]
            assert [c["case"] for c in rnd["cases"]] == (
                cases if idx < 2 else cases[::-1]
            )
            late = []
            ttfts = []
            traffic = []
            calls = []
            for c in rnd["cases"]:
                name = c["case"]
                raw = folder / f"{idx}-{name}"
                file = raw / "http-result.json"
                http = read(file)
                user = http["users"][name]
                assert (
                    list(http["users"]) == [name]
                    and http["client_peak_inflight"] == 1
                    and sha(file) == c["http_result_sha256"]
                )
                offered = sha(raw / "http-workload.json")
                assert workload.setdefault(name, offered) == offered
                (turn,) = [
                    t
                    for t in (
                        json.loads(z)
                        for z in (raw / "turns.jsonl").read_text().splitlines()
                    )
                    if "session" in t
                ]
                arrivals = user["client_arrivals_s"]
                ids = user["ids"]
                assert len(arrivals) == len(ids) == 64 and all(
                    a <= b for a, b in zip(arrivals, arrivals[1:])
                )
                assert (
                    turn["session"] == name
                    and turn["client_output_ids"] == c["generated_ids"] == ids
                    and turn["client_arrivals_s"] == arrivals
                )
                assert turn["ttft"] == user["ttft_s"] == c["ttft_s"]
                assert arrivals[-1] - arrivals[33] == c["late_seconds"]
                accurate &= c["ids_match_control"] and ids == expected_ids.setdefault(
                    name, ids
                )
                steps = c["steps"]
                assert len(steps) == 63 and [s["position"] for s in steps] == list(
                    range(c["prompt_tokens"], c["prompt_tokens"] + 63)
                )
                assert all(
                    s["slot"] == user["slot"]
                    and s["counts"]["router_host_round_trips"] == 48
                    for s in steps
                )
                late.append(c["late_seconds"])
                ttfts.append(turn["ttft"])
                traffic.extend(s["counts"]["expert_upload_bytes"] for s in steps[-30:])
                calls.extend(s["counts"]["expert_upload_calls"] for s in steps[-30:])
                sources.append(
                    dict(
                        case=name,
                        round=idx,
                        http_sha256=sha(file),
                        turns_sha256=sha(raw / "turns.jsonl"),
                        workload_sha256=offered,
                    )
                )
            assert (
                len(traffic) == 120
                and 120 / sum(late) == rnd["tok_s"]
                and median(ttfts) == rnd["median_ttft_s"]
            )
            summaries.append(
                dict(
                    arm=arm,
                    tok_s=rnd["tok_s"],
                    median_ttft_s=rnd["median_ttft_s"],
                    mean_expert_bytes=mean(traffic),
                    mean_upload_calls=mean(calls),
                )
            )
            if "backing_before" in rnd:
                before, after = rnd["backing_before"], rnd["backing_after"]
                for sample in (before, after):
                    assert (
                        sample["overlay_file_bytes"]
                        == load["overlay"]["backing_file_bytes"]
                    )
                    assert (
                        sample["resident_pages"] is None
                        or 0 <= sample["resident_pages"] <= sample["overlay_pages"]
                    )
                delta = {
                    k: v - before["counters"][k] for k, v in after["counters"].items()
                }
                assert min(delta.values()) >= 0
                summaries[-1].update(
                    host_counters_delta=delta,
                    overlay_resident_pages=[
                        before["resident_pages"],
                        after["resident_pages"],
                    ],
                    overlay_pages=before["overlay_pages"],
                    sampling_ms=[before["elapsed_ms"], after["elapsed_ms"]],
                )
        by_key = {}
        activity = load["activity"]
        if activity:
            assert len(activity["steps"]) == 4
            assert {s["case"] for s in activity["steps"]} == load["late_tiers"].keys()
            for pair in load["late_tiers"].values():
                assert len(pair) == 2
                for reading in pair:
                    tier = report["setting"]["borrowed_tier_bytes"].index(
                        reading["borrowed_bytes"]
                    )
                    assert (
                        tier == reading["tier"]
                        and reading["slots"] == layout["tiers"][tier]
                    )
            for s in activity["steps"]:
                key = (s["case"], s["position"])
                assert key not in by_key and s["arm"] == arm
                for rnd in load["rounds"]:
                    c = next(c for c in rnd["cases"] if c["case"] == key[0])
                    i = key[1] - 1
                    step = c["steps"][i]
                    assert (
                        s["input"] == [[step["slot"], c["generated_ids"][i]]]
                        and s["output"] == [c["generated_ids"][i + 1]]
                        and s["starting_positions"] == [step["position"]]
                    )
                    assert all(s["counters"][k] == v for k, v in step["counts"].items())
                assert (
                    sum(
                        k["calls"]
                        for k in s["kernels_by_time"]
                        if "ink2g_solo_bf16_kernel<" in k["kernel"]
                    )
                    == 88
                )
                assert (
                    sum(
                        k["calls"]
                        for k in s["kernels_by_time"]
                        if "inkling_router_topk<" in k["kernel"]
                    )
                    == 48
                )
                by_key[key] = {
                    k: s[k]
                    for k in (
                        "input",
                        "output",
                        "starting_positions",
                        "kernel_ms",
                        "h2d_outside_kernels_ms",
                        "idle_ms",
                        "wall_ms",
                        "counters",
                    )
                }
        if accurate:
            assert len(by_key) == 4
        captures = load.get("captured_routes", {})
        if accurate:
            assert set(captures) == set(cases)
        profile = {}
        for name, record in captures.items():
            checks = []
            for rnd in load["rounds"]:
                c = next(c for c in rnd["cases"] if c["case"] == name)
                assert (
                    record["generated_ids"] == c["generated_ids"]
                    and len(record["native_steps"]) == len(c["steps"]) == 63
                )
                checks.append(
                    sum(
                        z == {k: s[k] for k in ("slot", "position", "counts")}
                        for z, s in zip(record["native_steps"], c["steps"], strict=True)
                    )
                )
            profile[name] = dict(
                route_sha256=record["sha256"],
                matched_native_grants_by_timed_round=checks,
                files=route_footprint(record, report["setting"]),
            )
        capture_profiles.append(profile)
        markers.append(by_key)
        preserved.append(bool(accurate))
    assert len(summaries) == 4 and len(sources) == 16
    paired = []
    for a, b, control in ((0, 1, 0), (3, 2, 2)):
        before, after = summaries[a], summaries[b]
        matching = []
        if markers[control] and markers[1]:
            assert markers[control].keys() == markers[1].keys()
            for key, original in markers[control].items():
                candidate = markers[1][key]
                assert all(
                    original[k] == candidate[k]
                    for k in ("input", "output", "starting_positions")
                )
                matching.append(
                    dict(
                        case=key[0],
                        position=key[1],
                        control=original,
                        candidate=candidate,
                    )
                )
        paired.append(
            dict(
                speedup=after["tok_s"] / before["tok_s"],
                mean_bytes_saved=before["mean_expert_bytes"]
                - after["mean_expert_bytes"],
                median_ttft_change_s=after["median_ttft_s"] - before["median_ttft_s"],
                marked_steps=matching,
            )
        )
    return dict(
        package_sha256=report["package_sha256"],
        checkpoint=report["checkpoint"],
        report_sha256=sha(path),
        rounds=summaries,
        paired=paired,
        quality_preserved=all(preserved),
        per_load_quality=preserved,
        exact_heads_per_load=[
            sum(v == report["expected_heads"][k] for k, v in l["heads"].items())
            for l in loads
        ],
        comparable_uncertain_heads=uncertainty,
        natural_grades=[l["grades"] for l in loads],
        raw_http=sources,
        verified_original_turn_files=16,
        untimed_file_route_profiles=capture_profiles,
        matched_control_and_expanded_route_histories=sum(
            all(name in p for p in capture_profiles)
            and len({p[name]["route_sha256"] for p in capture_profiles}) == 1
            for name in cases
        ),
        promoted=all(preserved) and all(pair["speedup"] > 1 for pair in paired),
    )
