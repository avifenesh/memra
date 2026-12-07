"""Run the retained-slot comparison with its verified Q8 grading helper."""

from hashlib import sha256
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
PRIOR = "b4e89f69df9567fe32c0404c7f3aff2eaff2eab1c1e390f9113815e8d5f3b6c7"


def main(package, output):
    engine = ROOT / "engine"
    parent = engine / f"memra-mel-kv-c4-k8v5-{BASE[:16]}"
    previous = engine / f"memra-mel-c4-q8-retention-{PRIOR[:16]}"
    path = parent / "run.py"
    assert sha256(path.read_bytes()).hexdigest() == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    spec = importlib.util.spec_from_file_location("baseline_driver", path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    own = baseline.verify(HERE, package)
    baseline.verify(parent, BASE)
    prior = baseline.verify(previous, PRIOR)
    assert own["focused_serving.py"] == prior["focused_serving.py"]
    control = engine / f"memra-mel-serving-77-{baseline.CONTROL[:16]}"
    baseline.verify(control, baseline.CONTROL)
    composition = json.loads((control / "comparison.json").read_bytes())
    assets = {name: previous / name for name in prior if name != "run.py"}
    assets.update({name: HERE / name for name in own if name != "run.py"})
    for name in ("armed.json", "host-budget-launcher"):
        assets[name] = parent / name
    composition["overrides"].update({name: name for name in assets})
    with tempfile.TemporaryDirectory(prefix="q8-retention-", dir=engine) as temp:
        overlay, runtime = Path(temp) / "overlay", Path(temp) / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(assets.get(name, control / name), overlay / name)
        compose = baseline.module("archived_composer", control / "run.py").compose
        identity = compose(engine / composition["parent_directory"], overlay, runtime, composition)
        sys.path[:0] = [str(runtime), str(engine / "layby-python-aiohttp-3.12.15"), str(engine / "mel-runtime-py313/deps")]
        baseline.module("visit_trial", runtime / "run.py").main(identity, output, backed_package=package)
    report = json.loads((output / "c4-retention.json").read_bytes())
    assert report["package_sha256"] == package and report["phase"] == "complete" and len(report["rounds"]) == 4


if __name__ == "__main__":
    out = ROOT / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    try:
        main(sys.argv[1], out)
    except Exception:
        error = out / "c4-error.pending"
        error.write_text(json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc())) + "\n")
        error.replace(out / "c4-error.json")
        raise
