"""Check independent CUDA outputs, then serve the matched four-user HTTP crossover."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASE = "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"
PINNED = "2010dbb9d6e90a6853d7f703152978309d8a54351daccb5e0ed769b26072d5b7"


def verify_result(report):
    pairs = [("grouped", "joint_epilogues")]
    assert report["phase"] == "complete" and report["timed_pairs"] == [list(pair) for pair in pairs]
    assert set(report["quality"]) == {"grouped", "joint_epilogues"}
    for a, b in pairs:
        trial = report["trials"][b]
        assert trial["phase"] == "complete" and [r["arm"] for r in trial["rounds"]] == [a, b, b, a]
        assert all(r["full_width_continuation_steps"] == 30 for r in trial["rounds"])
    if all(v["exact_http_paths"] for v in report["quality"].values()):
        assert len(report["activity"]["steps"]) == len(report["epilogue_activity"]) == 4


def main(package, out):
    engine = ROOT / "engine"
    base = engine / f"memra-mel-kv-c4-k8v5-{BASE[:16]}"
    pinned = engine / f"memra-mel-c4-q8-pinned-retained-{PINNED[:16]}"
    path = base / "run.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    spec = importlib.util.spec_from_file_location("baseline_driver", path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    own = baseline.verify(HERE, package)
    probe = json.loads(subprocess.check_output(["/opt/venv/bin/python", HERE / "gpu_check.py"], text=True))
    assert probe["receipts"]["joint"]["commit"] == json.loads((HERE / "cache-build.json").read_bytes())["native_commit"]
    receipt = out / "gpu-check.pending"
    receipt.write_text(json.dumps(dict(probe, package_sha256=package), indent=2) + "\n")
    receipt.replace(out / "gpu-check.json")
    baseline.verify(base, BASE)
    files = baseline.verify(pinned, PINNED)
    control = engine / f"memra-mel-serving-77-{baseline.CONTROL[:16]}"
    baseline.verify(control, baseline.CONTROL)
    composition = json.loads((control / "comparison.json").read_bytes())
    sources = {name: pinned / name for name in files if name != "run.py"}
    sources.update({name: HERE / name for name in own if name != "run.py"})
    for name in ("armed.json", "host-budget-launcher"):
        sources[name] = base / name
    composition["overrides"].update({name: name for name in sources})
    with tempfile.TemporaryDirectory(prefix="joint-epilogues-", dir=engine) as temp:
        overlay, runtime = Path(temp) / "overlay", Path(temp) / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(sources.get(name, control / name), overlay / name)
        compose = baseline.module("archived_composer", control / "run.py").compose
        identity = compose(engine / composition["parent_directory"], overlay, runtime, composition)
        sys.path[:0] = [str(runtime), str(engine / "layby-python-aiohttp-3.12.15"), str(engine / "mel-runtime-py313/deps")]
        baseline.module("visit_trial", runtime / "run.py").main(identity, out, backed_package=package)
    verify_result(json.loads((out / "c4-joint-epilogues.json").read_bytes()))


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
