"""Run the four-user static expert residency crossover on the pinned Q8 engine."""

from contextlib import contextmanager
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
PINNED = "2010dbb9d6e90a6853d7f703152978309d8a54351daccb5e0ed769b26072d5b7"
JOINT = "cee267c0432970a8639087d87ac92584c2ee57d4d801e1292447ed9ddb85eae7"


def verify_result(report):
    assert report["phase"] == "complete" and [v["arm"] for v in report["loads"]] == [
        "control",
        "expanded",
        "control",
    ]
    assert len(report["comparisons"]) == 4
    for load in report["loads"]:
        assert len(load["rounds"]) == 2 and len(load["heads"]) == 28
        assert all(row["full_width_continuation_steps"] == 30 for row in load["rounds"])
        if load["quality"]["matched_64_token_paths"]:
            if "serving_control" in report:
                assert [s["position"] for s in load["activity"]["steps"]] == [34, 36]
            else:
                assert len(load["activity"]["steps"]) == 3


@contextmanager
def runtime_for(folder, package, engine):
    base = engine / f"memra-mel-kv-c4-k8v5-{BASE[:16]}"
    pinned = engine / f"memra-mel-c4-q8-pinned-retained-{PINNED[:16]}"
    path = base / "run.py"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    )
    spec = importlib.util.spec_from_file_location("baseline_driver", path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    own = baseline.verify(folder, package)
    baseline.verify(base, BASE)
    files = baseline.verify(pinned, PINNED)
    control = engine / f"memra-mel-serving-77-{baseline.CONTROL[:16]}"
    baseline.verify(control, baseline.CONTROL)
    composition = json.loads((control / "comparison.json").read_bytes())
    sources = {name: pinned / name for name in files if name != "run.py"}
    if "placement-control.json" in own:
        joint = engine / f"memra-mel-c4-q8-joint-shortlist-{JOINT[:16]}"
        baseline.verify(joint, JOINT)
        sources["pinned_serving.py"] = pinned / "focused_serving.py"
        sources["joint_admission.py"] = joint / "focused_serving.py"
        for name in (
            "visit-retention.native",
            "cache-build.json",
            "eight-projections.json",
            "heldout_http.py",
        ):
            sources[name] = joint / name
    sources.update({name: folder / name for name in own if name != "run.py"})
    for name in ("armed.json", "host-budget-launcher"):
        sources[name] = base / name
    composition["overrides"].update({name: name for name in sources})
    with tempfile.TemporaryDirectory(prefix="expanded-residency-", dir=engine) as temp:
        overlay, runtime = Path(temp) / "overlay", Path(temp) / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(sources.get(name, control / name), overlay / name)
        compose = baseline.module("archived_composer", control / "run.py").compose
        identity = compose(
            engine / composition["parent_directory"], overlay, runtime, composition
        )
        sys.path[:0] = [
            str(runtime),
            str(engine / "layby-python-aiohttp-3.12.15"),
            str(engine / "mel-runtime-py313/deps"),
        ]
        yield baseline, runtime, identity


def main(package, out):
    with runtime_for(HERE, package, ROOT / "engine") as (baseline, runtime, identity):
        baseline.module("visit_trial", runtime / "run.py").main(
            identity, out, backed_package=package
        )
    verify_result(json.loads((out / "c4-residency.json").read_bytes()))


if __name__ == "__main__":
    out = ROOT / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    try:
        main(sys.argv[1], out)
    except Exception:
        path = out / "c4-error.pending"
        path.write_text(
            json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
            + "\n"
        )
        path.replace(out / "c4-error.json")
        raise
