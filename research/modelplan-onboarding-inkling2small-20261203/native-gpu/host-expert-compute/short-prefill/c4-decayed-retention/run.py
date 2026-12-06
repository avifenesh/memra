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
BASE = "aa97fb720ca0ede9736c1a01f0e82b65b7be287b4996d8c0ecdf1cceed5b203a"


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
    baseline.verify(HERE, package)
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
