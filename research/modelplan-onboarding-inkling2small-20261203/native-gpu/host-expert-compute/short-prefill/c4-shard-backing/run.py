"""Compose a matched four-user checkpoint-backing crossover from the pinned C4 sponsor package."""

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
BASE = "aa97fb720ca0ede9736c1a01f0e82b65b7be287b4996d8c0ecdf1cceed5b203a"


def run(package, out):
    parent = ROOT / "engine" / ("memra-mel-kv-c4-k8v5-" + BASE[:16])
    driver = parent / "run.py"
    assert (
        hashlib.sha256(driver.read_bytes()).hexdigest()
        == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    )
    spec = importlib.util.spec_from_file_location("c4_baseline", driver)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.verify(HERE, package)
    baseline.verify(parent, BASE)
    control = ROOT / "engine" / ("memra-mel-serving-77-" + baseline.CONTROL[:16])
    baseline.verify(control, baseline.CONTROL)
    composer = baseline.module("serving_composer", control / "run.py")
    composition = json.loads((control / "comparison.json").read_bytes())
    replacements = {
        name: HERE / name
        for name in (
            "focused_serving.py",
            "parent-result.json",
            "physical-verification.json",
            "device_preload.py",
            "device-preload-plan.json",
            "decode-gather-fixture.json",
            "host-gather.so",
            "host_gather_profile.py",
            "late_cpu.py",
            "control-placement.json",
            "control-qualification.json",
            "control-range-ledger.json",
            "control-host-pack-plan.json",
            "host-budget-long-placement.json",
            "host-budget-long-qualification.json",
            "host-budget-long-range-ledger.json",
            "host-pack-plan.json",
        )
    }
    for name in (
        "visit-retention.native",
        "heldout_http.py",
        "visit_serving.py",
        "host-budget-launcher",
        "armed.json",
        "cache-build.json",
    ):
        replacements[name] = parent / name
    replacements["cache_control.py"] = parent / "focused_serving.py"
    for name in replacements:
        composition["overrides"][name] = name
    with tempfile.TemporaryDirectory(
        prefix="c4-shard-backing-", dir=ROOT / "engine"
    ) as temp:
        work = Path(temp)
        overlay = work / "overlay"
        runtime = work / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(replacements.get(name, control / name), overlay / name)
        identity = composer.compose(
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
            identity, out, backed_package=package
        )
        result = json.loads((out / "c4-backing.json").read_bytes())
        assert result["phase"] == "complete" and len(result["rounds"]) == 4


if __name__ == "__main__":
    out = ROOT / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    try:
        run(sys.argv[1], out)
    except Exception:
        staged = out / "c4-error.pending"
        staged.write_text(
            json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
            + "\n"
        )
        staged.replace(out / "c4-error.json")
        raise
