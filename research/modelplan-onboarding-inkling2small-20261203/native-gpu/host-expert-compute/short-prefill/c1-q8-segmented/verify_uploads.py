"""Reconstruct the two solo upload modes from raw client arrivals and CUDA markers."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_markers(report, shortlist):
    steps = report["activity"]["steps"]
    assert len(steps) == 8 and {s["marker"] for s in steps} == set(range(1, 9))
    by_arm = {arm: {(s["case"], s["position"]): s for s in steps if s["arm"] == arm}
              for arm in ("fields", "segments")}
    assert by_arm["fields"].keys() == by_arm["segments"].keys()
    assert len(by_arm["fields"]) == 4 and {p for _, p in by_arm["fields"]} == {34, 60}
    for step in steps:
        labels = ("ink2g_route_kernel(", "inkling_router_topk<")
        counts = [sum(k["calls"] for k in step["kernels_by_time"] if label in k["kernel"])
                  for label in labels]
        assert counts == ([0, 48] if shortlist else [48, 0]), (step["marker"], counts)
    rows = []
    for key, first in by_arm["fields"].items():
        second = by_arm["segments"][key]
        for name in ("input", "output", "starting_positions"):
            assert first[name] == second[name]
        for name, value in first["counters"].items():
            if name != "expert_upload_calls":
                assert second["counters"][name] == value
        pair = (first, second)
        values = lambda field: [s[field] for s in pair]
        native = [s["counters"]["expert_upload_calls"] for s in pair]
        device = values("h2d_calls")
        assert native[0] > native[1] and device[0] - device[1] == native[0] - native[1]
        assert first["h2d_bytes"] == second["h2d_bytes"]
        rows.append(dict(case=key[0], position=key[1], native_calls=native, device_calls=device,
                         device_bytes=values("h2d_bytes"), h2d_ms=values("h2d_ms"),
                         wall_ms=values("wall_ms"), idle_ms=values("idle_ms"), kernel_ms=values("kernel_ms"),
                         exposed_h2d_ms=values("h2d_outside_kernels_ms")))
    recorded = {(s["case"], s["position"]): s for s in report["transfer_comparison"]}
    assert len(recorded) == 4
    for row in rows:
        prior = recorded[row["case"], row["position"]]
        assert not prior["differing_work"]
        for field in ("native_calls", "device_calls", "device_bytes", "h2d_ms", "wall_ms", "idle_ms", "kernel_ms"):
            assert prior[field] == row[field]
    return rows


def check_quality(report, prior=None):
    quality = report["quality"]
    assert quality["measured_quality_preserved"] and quality["exact_answer_paths"] and quality["exact_http_paths"]
    assert quality["exact_uncertain_heads"] == quality["uncertain_heads"] == 10
    heads = quality["heads"]
    assert len(heads) == 28 and all(s["fp32_exact"] and s["max_abs"] == 0 for s in heads.values())
    grades = quality["grades"]["fields"]
    assert quality["grades"]["segments"] == grades
    paths = {s["case"]: s["generated_ids"] for s in report["rounds"][0]["cases"]}
    assert len(paths) == len(grades["cases"]) == 4
    assert all({s["case"]: s["generated_ids"] for s in r["cases"]} == paths for r in report["rounds"])
    if prior is not None:
        assert prior["phase"] == "complete" and prior["cache"] == report["cache"] == "q8"
        assert all(prior[k] == report[k] for k in ("checkpoint", "gpu", "reference_sha256"))
        assert prior["quality"]["grades"]["shortlist"] == grades
        assert {k: v["sha256"] for k, v in heads.items()} == {
            k: v["sha256"] for k, v in prior["quality"]["heads"].items()}
        for r in prior["rounds"]:
            if r["arm"] == "shortlist":
                assert {s["case"]: s["generated_ids"] for s in r["cases"]} == paths
    return dict(exact_heads=len(heads), exact_uncertain_heads=quality["exact_uncertain_heads"],
                natural_correct=grades["correct"], hosted_correct=grades["hosted_correct"], capped=grades["capped"])


def verify(folder, shortlist_reference=None):
    path = folder / "c1-trace.json"
    report = read(path)
    assert report["phase"] == "complete" and report["cache"] == "q8"
    assert [r["arm"] for r in report["rounds"]] == ["fields", "segments", "segments", "fields"]
    root = folder / report["directory"]
    rounds, raw_http = [], []
    fields = ("expert_upload_bytes", "expert_cache_hits", "expert_cache_misses", "kernel_launches", "router_host_round_trips")
    for index, row in enumerate(report["rounds"]):
        elapsed, ttft, calls = [], [], []
        for case in row["cases"]:
            key = case["case"]
            raw = root / f"{index}-{row['arm']}-{key}" / "http-result.json"
            identity = digest(raw)
            assert identity == case["http_result_sha256"]
            result = read(raw)
            assert list(result["users"]) == [key] and result["client_peak_inflight"] == 1
            user = result["users"][key]
            assert user["ids"] == case["generated_ids"] and len(user["ids"]) == 64
            times = user["client_arrivals_s"]
            assert len(times) == 64 and all(a <= b for a, b in zip(times, times[1:]))
            elapsed.append(times[63] - times[33])
            ttft.append(user["ttft_s"])
            assert elapsed[-1] == case["late_seconds"] and ttft[-1] == case["ttft_s"]
            assert len(case["steps"]) == 63
            calls.append(sum(s["counts"]["expert_upload_calls"] for s in case["steps"][-30:]))
            raw_http.append(dict(round=index, case=key, sha256=identity))
        assert len(elapsed) == 4 and sum(s["prompt_tokens"] for s in row["cases"]) == 795
        rate = 120 / sum(elapsed)
        assert rate == row["late_tok_s"] and median(ttft) == row["median_ttft_s"]
        rounds.append(dict(arm=row["arm"], late_tok_s=rate, median_ttft_s=median(ttft), late_upload_calls=sum(calls)))
    for left, right in ((0, 1), (3, 2)):
        for a, b in zip(report["rounds"][left]["cases"], report["rounds"][right]["cases"]):
            assert a["case"] == b["case"] and a["generated_ids"] == b["generated_ids"]
            for x, y in zip(a["steps"], b["steps"]):
                assert x["slot"] == y["slot"] and x["position"] == y["position"]
                assert all(x["counts"][field] == y["counts"][field] for field in fields)
    assert len(report["matched_pairs"]) == len(report["archived_control_checks"]) == 8
    assert all(s["same_ids"] and not s["changed_work"] for s in report["matched_pairs"])
    assert all(s["same_copy_counts"] and s["same_ids"] and not s["changed_work"] for s in report["archived_control_checks"])
    pooled = {arm: 2 / sum(1 / r["late_tok_s"] for r in rounds if r["arm"] == arm) for arm in ("fields", "segments")}
    return dict(package_sha256=report["package_sha256"], report_sha256=digest(path), rounds=rounds, raw_http=raw_http,
                paired_speedups=[rounds[b]["late_tok_s"] / rounds[a]["late_tok_s"] for a, b in ((0, 1), (3, 2))],
                pooled_tok_s=pooled, shortlist_reference_sha256=digest(shortlist_reference) if shortlist_reference else None,
                quality=check_quality(report, read(shortlist_reference) if shortlist_reference else None),
                markers=check_markers(report, shortlist_reference is not None))


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
