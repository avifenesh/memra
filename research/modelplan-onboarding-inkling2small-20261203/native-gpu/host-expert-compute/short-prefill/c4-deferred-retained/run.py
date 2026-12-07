"""Run the matched C4 expert-transfer crossover on the same verified native binary."""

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


def main(package, out):
    parent = ROOT / "engine" / ("memra-mel-kv-c4-k8v5-" + BASE[:16])
    driver = parent / "run.py"
    assert hashlib.sha256(driver.read_bytes()).hexdigest() == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    spec = importlib.util.spec_from_file_location("baseline_driver", driver)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.verify(HERE, package)
    baseline.verify(parent, BASE)
    control = ROOT / "engine" / ("memra-mel-serving-77-" + baseline.CONTROL[:16])
    baseline.verify(control, baseline.CONTROL)
    compose = baseline.module("archived_composer", control / "run.py").compose
    composition = json.loads((control / "comparison.json").read_bytes())
    replacements = {
        "focused_serving.py": HERE / "focused_serving.py",
        "copy_loop.py": HERE / "copy_loop.py",
        "cache_control.py": parent / "focused_serving.py",
        "visit_serving.py": HERE / "visit_serving.py",
        "heldout_http.py": HERE / "heldout_http.py",
        "parent-result.json": HERE / "parent-result.json",
        "host_gather_profile.py": HERE / "host_gather_profile.py",
        "host-gather.so": HERE / "host-gather.so",
        "host-gather-fixture.json": HERE / "host-gather-fixture.json",
    }
    for name in ("visit-retention.native", "armed.json", "host-budget-launcher", "cache-build.json"):
        replacements[name] = parent / name
    for name in ("transfer_trace.py", "activity.cpp", "host_trace.cpp", "trace_now.inc", "check_deferred.cpp",
                 "c4_trace_timing.py", "c4_device_activity.py", "c4_driver_profile.py", "kernel_costs.py"):
        replacements[name] = HERE / name
    for name in replacements:
        composition["overrides"][name] = name
    with tempfile.TemporaryDirectory(prefix="c4-retained-", dir=ROOT / "engine") as temp:
        work = Path(temp)
        overlay, runtime = work / "overlay", work / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(replacements.get(name, control / name), overlay / name)
        composed = compose(ROOT / "engine" / composition["parent_directory"], overlay, runtime, composition)
        sys.path[:0] = [str(runtime), str(ROOT / "engine/layby-python-aiohttp-3.12.15"),
                        str(ROOT / "engine/mel-runtime-py313/deps")]
        baseline.module("visit_trial", runtime / "run.py").main(composed, out, backed_package=package)
        result = json.loads((out / "c4-retained.json").read_bytes())
        assert result["phase"] == "complete" and len(result["rounds"]) == 4
        assert result["copy_loop"]["phase"] == "complete" and len(result["copy_loop"]["pairs"]) == 2


if __name__ == "__main__":
    out = ROOT / "results" / HERE.name
    out.mkdir(exist_ok=True, parents=True)
    try:
        main(sys.argv[1], out)
    except Exception:
        pending = out / "c4-error.pending"
        pending.write_text(json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc())) + "\n")
        pending.replace(out / "c4-error.json")
        raise
