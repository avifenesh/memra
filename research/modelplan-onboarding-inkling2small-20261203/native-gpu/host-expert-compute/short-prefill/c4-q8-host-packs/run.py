"""Run the four-user immutable host pack comparison with the selected joint serving baseline."""

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASE = "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"
PINNED = "2010dbb9d6e90a6853d7f703152978309d8a54351daccb5e0ed769b26072d5b7"


def verify_result(report):
    pairs = [("grouped", "host_packs")]
    assert report["phase"] == "complete" and report["timed_pairs"] == [list(pair) for pair in pairs]
    assert set(report["quality"]) == {"grouped", "host_packs"}
    capture=report["route_capture"]
    assert capture["grants"]==63 and len(capture["timed_matching_grants"])==2
    assert all(0 <= n <= 63 for n in capture["timed_matching_grants"])
    for a, b in pairs:
        trial = report["trials"][b]
        assert trial["phase"] == "complete" and [r["arm"] for r in trial["rounds"]] == [a, b, b, a]
        assert all(r["full_width_continuation_steps"] == 30 for r in trial["rounds"])
    if all(v["exact_http_paths"] for v in report["quality"].values()):
        assert len(report["activity"]["steps"]) == len(report["host_pack_activity"]) == 4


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
    test = json.loads((HERE/'dma-test-build.json').read_bytes())
    assert test['test_binary_sha256'] == own['host-pack-tests.native']
    result=subprocess.run([str(HERE/'host-pack-tests.native'),'--ignored','--exact',test['test'],'--test-threads=1'],capture_output=True,text=True)
    if result.returncode or 'test result: ok. 1 passed; 0 failed' not in result.stdout:
        raise RuntimeError('Native cached DMA preflight failed: '+result.stdout[-1600:]+result.stderr[-600:])
    (out/'dma-preflight.json').write_text(json.dumps(dict(package_sha256=package,**test,output=result.stdout),indent=2)+'\n')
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
    with tempfile.TemporaryDirectory(prefix="retained-host-packs-", dir=engine) as temp:
        overlay, runtime = Path(temp) / "overlay", Path(temp) / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(sources.get(name, control / name), overlay / name)
        compose = baseline.module("archived_composer", control / "run.py").compose
        identity = compose(engine / composition["parent_directory"], overlay, runtime, composition)
        sys.path[:0] = [str(runtime), str(engine / "layby-python-aiohttp-3.12.15"), str(engine / "mel-runtime-py313/deps")]
        baseline.module("visit_trial", runtime / "run.py").main(identity, out, backed_package=package)
    verify_result(json.loads((out / "c4-host-packs.json").read_bytes()))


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
