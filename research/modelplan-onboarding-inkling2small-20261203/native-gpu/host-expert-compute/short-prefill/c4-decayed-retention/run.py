"""Run the four-client retention crossover against the sealed baseline fixtures."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASE = "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"


def verify_projection_result(result):
    assert result["phase"] == "complete"
    if "timed_pairs" in result:
        pairs = result["timed_pairs"]
        assert pairs == [["six", "seven"], ["seven", "eight"]]
        assert set(result["trials"]) == {after for _, after in pairs}
        assert set(result["quality"]) == {"six", "seven", "eight"}
        for before, after in pairs:
            trial = result["trials"][after]
            assert trial["phase"] == "complete"
            assert [r["arm"] for r in trial["rounds"]] == [before, after, after, before]
            assert all(r["full_width_continuation_steps"] == 30 for r in trial["rounds"])
    else:
        assert len(result["trial"]["rounds"]) == 4


def main(package, out):
    parent = ROOT / "engine" / ("memra-mel-kv-c4-k8v5-" + BASE[:16])
    driver = parent / "run.py"
    assert (
        hashlib.sha256(driver.read_bytes()).hexdigest()
        == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    )
    spec = importlib.util.spec_from_file_location("baseline_driver", driver)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    files = baseline.verify(HERE, package)
    baseline.verify(parent, BASE)
    control = ROOT / "engine" / ("memra-mel-serving-77-" + baseline.CONTROL[:16])
    baseline.verify(control, baseline.CONTROL)
    compose = baseline.module("archived_composer", control / "run.py").compose
    composition = json.loads((control / "comparison.json").read_bytes())
    replacements = {
        "focused_serving.py": HERE / "focused_serving.py",
        "cache_control.py": parent / "focused_serving.py",
        "visit_serving.py": HERE / "visit_serving.py",
        "heldout_http.py": HERE / "heldout_http.py",
        "parent-result.json": HERE / "parent-result.json",
        "visit-retention.native": HERE / "visit-retention.native",
        "cache-build.json": HERE / "cache-build.json",
    }
    for name in ("armed.json", "host-budget-launcher"):
        replacements[name] = parent / name
    fixed = "resident-study.json" in files
    cold_backing = "overlay-qualified.json" in files
    solo_trace = "solo-reference.json" in files
    q8_retention = "q8-projection-result.json" in files
    router = "router-plan.json" in files
    transfer = "q8-transfer-reference.json" in files
    if transfer:
        assert router
        replacements["q8-transfer-reference.json"] = HERE / "q8-transfer-reference.json"
    restored = "restored-budget.json" in files
    assert sum((fixed, cold_backing, restored)) <= 1
    if cold_backing or restored:
        for name in ("visit-retention.native", "cache-build.json", "visit_serving.py", "heldout_http.py"):
            replacements[name] = parent / name
    if restored:
        for name in ("restored-budget.json", "restored-policy.json"):
            replacements[name] = HERE / name
    if cold_backing:
        for name in ("extent_layout.py", "extent-launcher", "file_backing.py", "whole_publisher.py", "expert-ranges.npz",
                     "trained-weights.json", "staged-placement.json", "extent-stages.json",
                     "overlay-qualified.json", "expert-policy.json", "late_cpu.py"):
            replacements[name] = HERE / name
    if solo_trace:
        assert cold_backing and not router
        for name in ("solo-reference.json", "scaling.py", "transfer_trace.py", "copy_loop.py", "activity.cpp",
                     "host_trace.cpp", "trace_now.inc", "check_deferred.cpp", "c4_trace_timing.py",
                     "c4_device_activity.py", "c4_driver_profile.py", "kernel_costs.py"):
            replacements[name] = HERE / name
        if "trajectories.json" in files:
            replacements["trajectories.json"] = HERE / "trajectories.json"
    if q8_retention:
        assert cold_backing and not router and not solo_trace
        for name in ("q8-projection-result.json", "retention_trial.py", "cache-build.json", "visit-retention.native",
                     "visit_serving.py", "heldout_http.py", "trajectories.json"):
            replacements[name] = HERE / name
    if router:
        assert cold_backing
        for name in ("visit-retention.native", "cache-build.json", "visit_serving.py", "cache_control.py",
                     "cold-result.json", "router-plan.json", "projection-plan.json", "projection_trial.py",
                     "grant_profiles.py", "trajectories.json", "transfer_trace.py", "copy_loop.py",
                     "activity.cpp", "host_trace.cpp", "trace_now.inc", "check_deferred.cpp", "c4_trace_timing.py",
                     "c4_device_activity.py", "c4_driver_profile.py", "kernel_costs.py"):
            replacements[name] = HERE / name
    if transfer:
        replacements["heldout_http.py"] = HERE / "heldout_http.py"
    if fixed:
        for name in (
            "resident-study.json",
            "retention_trial.py",
            "host-pack-plan.json",
            "control-host-pack-plan.json",
        ):
            replacements[name] = HERE / name
        for prefix in ("control", "host-budget-long"):
            for kind in ("placement", "policy", "qualification", "range-ledger"):
                name = f"{prefix}-{kind}.json"
                replacements[name] = HERE / name
    for name in replacements:
        composition["overrides"][name] = name
    with tempfile.TemporaryDirectory(prefix="c4-decayed-", dir=ROOT / "engine") as temp:
        work = Path(temp)
        overlay, runtime = work / "overlay", work / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(replacements.get(name, control / name), overlay / name)
        composed = compose(
            ROOT / "engine" / composition["parent_directory"],
            overlay,
            runtime,
            composition,
        )
        sys.path[:0] = [
            str(runtime),
            str(ROOT / "engine/layby-python-aiohttp-3.12.15"),
            str(ROOT / "engine/mel-runtime-py313/deps"),
        ]
        baseline.module("visit_trial", runtime / "run.py").main(
            composed, out, backed_package=package
        )
        if fixed:
            result = json.loads((out / "c4-fixed.json").read_bytes())
            assert result["phase"] == "complete" and len(result["loads"]) == 3
        elif transfer:
            result = json.loads((out / "c4-transfer.json").read_bytes())
            assert result["phase"] == "complete" and len(result["trial"]["rounds"]) == 4
        elif router:
            result = json.loads((out / "c4-cold-router.json").read_bytes())
            verify_projection_result(result)
        elif solo_trace:
            result = json.loads((out / "c1-trace.json").read_bytes())
            assert result["phase"] == "complete" and len(result["activity"]["steps"]) == 8
        elif q8_retention:
            result = json.loads((out / "c4-retention.json").read_bytes())
            assert result["phase"] == "complete" and len(result["rounds"]) == 4
        elif cold_backing:
            result = json.loads((out / "c4-cold-experts.json").read_bytes())
            assert result["phase"] == "complete" and len(result["rounds"]) == 2
        elif restored:
            result = json.loads((out / "c4-restored.json").read_bytes())
            assert result["phase"] == "complete" and len(result["rounds"]) == 2
        else:
            result = json.loads((out / "c4-retention.json").read_bytes())
            assert result["phase"] == "complete" and len(result["rounds"]) == 4


if __name__ == "__main__":
    out = ROOT / "results" / HERE.name
    out.mkdir(exist_ok=True, parents=True)
    try:
        main(sys.argv[1], out)
    except Exception:
        pending = out / "c4-error.pending"
        pending.write_text(
            json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
            + "\n"
        )
        pending.replace(out / "c4-error.json")
        raise
