"""Run the request-selectable BF16 projections in the qualified solo harness."""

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
SOLO = "018d17036f61de0361507974beffa144d589612547318b5258e447ad1f6c0c1f"


def overrides(base, solo, files, candidate, native):
    replace = {name: solo / name for name in files if name not in {"run.py", "focused_serving.py"}}
    replace["solo_upload_trial.py"] = solo / "focused_serving.py"
    for name in ("armed.json", "host-budget-launcher", "visit_serving.py", "heldout_http.py"):
        replace[name] = base / name
    replace["cache_control.py"] = candidate / "cache_control.py"
    replace["focused_serving.py"] = candidate / "focused_serving.py"
    for name in ("cache-build.json", "visit-retention.native"):
        replace[name] = (candidate if native else base) / name
    replace["qualified-solo.json"] = candidate / "qualified-solo.json"
    return replace


def main(package, out):
    engine = ROOT / "engine"
    base = engine / f"memra-mel-kv-c4-k8v5-{BASE[:16]}"
    solo = engine / f"memra-mel-c1-q8-segmented-{SOLO[:16]}"
    path = base / "run.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    spec = importlib.util.spec_from_file_location("baseline_driver", path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    own = baseline.verify(HERE, package)
    baseline.verify(base, BASE)
    files = baseline.verify(solo, SOLO)
    control = engine / f"memra-mel-serving-77-{baseline.CONTROL[:16]}"
    baseline.verify(control, baseline.CONTROL)
    composition = json.loads((control / "comparison.json").read_bytes())
    native = "visit-retention.native" in own
    sources = overrides(base, solo, files, HERE, native)
    composition["overrides"].update({name: name for name in sources})
    with tempfile.TemporaryDirectory(prefix="c1-projections-", dir=engine) as temp:
        overlay, runtime = Path(temp) / "overlay", Path(temp) / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(sources.get(name, control / name), overlay / name)
        compose = baseline.module("archived_composer", control / "run.py").compose
        identity = compose(engine / composition["parent_directory"], overlay, runtime, composition)
        sys.path[:0] = [str(runtime), str(engine / "layby-python-aiohttp-3.12.15"),
                        str(engine / "mel-runtime-py313/deps")]
        baseline.module("visit_trial", runtime / "run.py").main(identity, out, backed_package=package)
    report = json.loads((out / "c1-trace.json").read_bytes())
    assert report["phase"] == "complete" and len(report["activity"]["steps"]) == 8
    arms = ["stock", "tuned"]
    assert [r["arm"] for r in report["rounds"]] == arms + arms[::-1]
    assert len(report["projection_comparison"]) == 4
    assert len(report["quality"]["heads"]) == 28
    from verify_result import verify
    verified = verify(out)
    pending = out / "http-verification.pending"
    pending.write_text(json.dumps(verified, indent=2) + "\n")
    pending.replace(out / "http-verification.json")


if __name__ == "__main__":
    out = ROOT / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    try:
        main(sys.argv[1], out)
    except Exception:
        path = out / "c4-error.pending"
        path.write_text(json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc())) + "\n")
        path.replace(out / "c4-error.json")
        raise
