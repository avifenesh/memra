"""Price routed-layer dependencies on the current qualified C1 and C4 CUDA traces."""

from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-cpu-shards"))
from expert_windows import duration, events, merged


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def price_window(step, window, history, rates):
    layers = window["layers"]
    starts = [l["route_readback_finished_ns"] for l in layers]
    stops = [l["last_reduction_ns"] for l in layers]
    assert len(layers) == 48 and all(a <= b for a, b in zip(stops, starts[1:]))
    groups = [[] for _ in layers]
    payload = calls = 0
    for lo, hi, _, kind, size, symbol in history:
        if not step["start_ns"] <= lo < step["end_ns"] or kind != 1 or symbol != "memcpy":
            continue
        assert hi <= step["end_ns"]
        # Pointer/rank tables occupy at most 3,072 bytes in these C1 and C4 traces.
        # Expert scale fields start at 4,608 bytes. Reconcile both bytes and calls.
        if size < 4096:
            continue
        i = bisect_right(starts, lo) - 1
        assert i >= 0 and hi <= stops[i], (step["marker"], i, size)
        groups[i].append((lo, hi, size))
        payload += size
        calls += 1
    assert payload == step["counters"]["expert_upload_bytes"] and calls == step["counters"]["expert_upload_calls"]
    outside = step["kernel_ms"] - sum(l["kernel_ms"] for l in layers)
    assert outside > 0
    floors = {"observed_copy_duration": outside, **{name: outside for name in rates}}
    priced = []
    for layer, group in zip(layers, groups):
        size = sum(n for _, _, n in group)
        transfer = duration(merged([(lo, hi) for lo, hi, _ in group])) / 1e6
        kernel = layer["kernel_ms"]
        copy_durations = {"observed_copy_duration": transfer,
                          **{name: size / (rate * 1e6) for name, rate in rates.items()}}
        for name, required in copy_durations.items():
            floors[name] += max(kernel, required)
        priced.append(dict(layer=layer["layer"], expert_bytes=size, expert_upload_calls=len(group),
                           weight_copy_ms=transfer, routed_kernels_ms=kernel, observed_region_ms=layer["until_last_reduction_ms"]))
    assert step["kernel_ms"] <= floors["observed_copy_duration"] <= step["wall_ms"] + 1e-6
    return dict(case=step.get("case"), position=step["position"], marker=step["marker"],
                observed_grant_ms=step["wall_ms"], kernel_only_ms=step["kernel_ms"],
                kernels_outside_routed_windows_ms=outside, expert_bytes=payload, upload_calls=calls,
                weight_copy_ms=sum(l["weight_copy_ms"] for l in priced),
                optimistic_step_ms=floors, layers=priced)


def summarize(folder, result, arm, users, rates, expected_windows):
    receipt = load(folder / result)
    regions = load(folder / "expert-windows.json")
    proof = load(folder / "expert-window-source.json")
    activity = receipt["activity"] if users == 1 else receipt["trace"]["activity"]
    assert receipt["phase"] == "complete" and receipt["package_sha256"] == regions["package_sha256"]
    assert regions["source_activity_sha256"] == activity["activity_sha256"] == proof["full"]
    packed = folder / "expert-windows.tsv.gz"
    assert digest(packed) == proof["archive_sha256"]
    raw = gzip.decompress(packed.read_bytes())
    assert sha256(raw).hexdigest() == proof["extracted"] == regions["activity_sha256"]
    history = events(raw)
    windows = []
    outside_symbols = Counter()
    for step, region in zip(activity["steps"], regions["windows"]):
        assert all(step[k] == region[k] for k in ("marker", "arm", "position"))
        if step["arm"] == arm:
            windows.append(price_window(step, region, history, rates))
            for symbol, cost in region["kernels_by_region"].items():
                outside_symbols[symbol] += cost["outside_expert_ms"]
    assert len(windows) == expected_windows
    conditional = {name: users * 1000 / mean(w["optimistic_step_ms"][name] for w in windows)
                   for name in windows[0]["optimistic_step_ms"]}
    return dict(checkpoint=receipt["checkpoint"], gpu=receipt["gpu"], arm=arm, users=users,
                report_sha256=digest(folder / result), full_activity_sha256=proof["full"],
                region_report_sha256=digest(folder / "expert-windows.json"), windows=windows,
                weights_reconciled_bytes=sum(w["expert_bytes"] for w in windows),
                mean_outside_kernels_ms=mean(w["kernels_outside_routed_windows_ms"] for w in windows),
                outside_kernels_by_symbol=[dict(symbol=k, mean_ms=v/len(windows))
                                           for k, v in outside_symbols.most_common() if v > 0],
                conditional_tok_s=conditional, kernel_only_tok_s=users * 1000 / mean(w["kernel_only_ms"] for w in windows))


def run():
    source = HERE / "measured-limits.json"
    calibration = load(source)
    rates = {k: calibration["rates_GB_s"][k] for k in ("registered_host_copy_replay", "pcie_line_rate")}
    solo = summarize(SHORT / "c1-q8-router", "c1-trace.json", "shortlist", 1, rates, 4)
    four = summarize(SHORT / "c4-q8-pinned-retained", "c4-transfer.json", "pinned", 4, rates, 3)
    pageable_eight = summarize(SHORT / "c4-q8-residual-projections", "c4-cold-router.json", "eight", 4, rates, 2)
    assert solo["gpu"] == four["gpu"] == pageable_eight["gpu"]
    assert solo["checkpoint"] == four["checkpoint"] == pageable_eight["checkpoint"] == calibration["checkpoint"]
    return dict(rates_GB_s=rates, rate_source_sha256=digest(source), solo=solo, four=four,
                four_pageable_eight_projections=pageable_eight,
                assumptions="These are conditional ceilings on the sampled grants. Keep current kernel durations and serialization, "
                "expert placement and transfer assignment. Demand loads begin after each layer's top-eight IDs return and finish "
                "before its final expert reduction. Allow perfect overlap with all kernels in that interval. Remove all idle time, "
                "CPU work, metadata transfers and other copies. The registered scenario assumes bulk registered bandwidth for every weight. "
                "The line-rate scenario gives every transfer the encoded PCIe link rate. Prediction, different placement, kernel speedups, "
                "parallel execution and another algorithm change these bounds. These grant samples do not estimate a sustained service maximum.")


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
