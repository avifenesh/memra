"""Run the four-user K8/V5 trial with the archived expert placement."""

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
CONTROL = "93456bca3ede3bfd69cc7410b8aabeda319a964bc4c63647e7e0bec6a72318af"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, identity):
    manifest = path / "files.json"
    assert digest(manifest) == identity
    files = json.loads(manifest.read_bytes())
    for name, expected in files.items():
        assert Path(name).name == name and digest(path / name) == expected
    return files


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def run(identity, out):
    files = verify(HERE, identity)
    control = ROOT / "engine" / f"memra-mel-serving-77-{CONTROL[:16]}"
    verify(control, CONTROL)
    base = module("verified_backed_slots", control / "run.py")
    composition = json.loads((control / "comparison.json").read_bytes())
    build = json.loads((HERE / "cache-build.json").read_bytes())
    assert build["binary_sha256"] == files["visit-retention.native"]
    assert build["control_package_sha256"] == CONTROL
    with tempfile.TemporaryDirectory(prefix="kv-precision-", dir=ROOT / "engine") as temp:
        folder = Path(temp)
        overlay = folder / "overlay"
        runtime = folder / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        replacements = ["focused_serving.py", "visit-retention.native", "cache-build.json", "host-budget-launcher",
                        "trajectories.json", "heldout_http.py", "visit_serving.py", "armed.json"]
        fold = "fold-reference.json" in files
        if fold:
            replacements.extend(("fold-reference.json", "fold_comparison.py", "grant_profiles.py"))
        if "projection-plan.json" in files:
            assert fold
            replacements.extend(("projection-plan.json", "projection_trial.py"))
        for name in replacements:
            composition["overrides"][name] = name
        for name in set(composition["overrides"].values()):
            source = (HERE if name in replacements else control) / name
            os.link(source, overlay / name)
        composed = base.compose(ROOT / "engine" / composition["parent_directory"], overlay, runtime, composition)
        sys.path[:0] = [str(runtime), str(ROOT / "engine/layby-python-aiohttp-3.12.15"),
                        str(ROOT / "engine/mel-runtime-py313/deps")]
        trial = module("verified_visit_trial", runtime / "run.py")
        trial.main(composed, out, backed_package=identity)
        result = json.loads((out / "kv-serving.json").read_bytes())
        expected = {"k8v5"} if fold else {"q8", "k8v5"}
        assert result["phase"] == "complete" and set(result["arms"]) == expected
        if fold:
            assert result["fold_comparison"]["parent_package_sha256"] == build["parent_package_sha256"]
        if "projection-plan.json" in files:
            assert result["projection_trial"]["phase"] == "complete"
        assert result["concurrency"] == 4
        status = dict(package_sha256=identity, phase="complete", native_commit=build["native_commit"],
                      cache_arms=list(result["arms"]), result="kv-serving.json")
        write(out / "status.json", status)


def write(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    directory = ROOT / "results" / HERE.name
    directory.mkdir(exist_ok=True, parents=True)
    try:
        run(sys.argv[1], directory)
    except Exception:
        write(directory / "kv-error.json", dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
        raise
