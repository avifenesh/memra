"""Check the native process environment and rejection of incorrect traces and outputs."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
SEGMENTED = SHORT / "c1-q8-segmented"
BASE = SHORT / "kv-c4-k8v5"
sys.path.insert(0, str(SEGMENTED))
from verify_uploads import check_markers, check_quality, digest, read


def launch_settings():
    sources = [BASE / "host-budget-launcher", HERE / "host-budget-launcher"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "cache-format").write_text("q8")
        native = root / "visit-retention.native"
        native.write_text(f"#!{sys.executable}\nimport os,json,sys\n"
                          "print(json.dumps([sys.argv[1:], dict(os.environ)]))\n")
        native.chmod(0o755)
        env = dict(os.environ, MEMRA_INKLING_ROUTER_TOPK="0")
        settings = []
        for path in sources:
            launcher = root / "cache-launcher"
            shutil.copyfile(path, launcher)
            settings.append(json.loads(subprocess.check_output(
                [sys.executable, str(launcher), "--model", "fixture", "262144"], env=env)))
    assert settings[0][0] == settings[1][0] == ["--model", "fixture", "262144"]
    env0, env1 = (row[1] for row in settings)
    assert env0.keys() == env1.keys() and env0["MEMRA_INKLING_ROUTER_TOPK"] == "0"
    assert env1["MEMRA_INKLING_ROUTER_TOPK"] == "1"
    assert [k for k in env0 if env0[k] != env1[k]] == ["MEMRA_INKLING_ROUTER_TOPK"]
    return True


def reject(fn, *args):
    try:
        fn(*args)
    except AssertionError:
        return True
    raise AssertionError("corrupted evidence passed verification")


def check():
    parent = read(SEGMENTED / "c1-trace.json")
    shortlist_path = SHORT / "c1-q8-router/c1-trace.json"
    shortlist = read(shortlist_path)
    check_markers(parent, False)
    check_quality(parent, shortlist)
    changed = deepcopy(parent)
    shortlist_sources = {(s["case"], s["position"]): s for s in shortlist["activity"]["steps"]
                         if s["arm"] == "shortlist"}
    for window in changed["activity"]["steps"]:
        candidates = shortlist_sources[window["case"], window["position"]]["kernels_by_time"]
        (selector,) = [k for k in candidates if "inkling_router_topk<" in k["kernel"]]
        window["kernels_by_time"] = [s for s in window["kernels_by_time"]
                                     if "ink2g_route_kernel(" not in s["kernel"]] + [deepcopy(selector)]
    check_markers(changed, True)
    changed["activity"]["steps"][0]["kernels_by_time"][-1]["calls"] -= 1
    assert reject(check_markers, changed, True)
    changed = deepcopy(parent)
    first = next(iter(changed["quality"]["heads"].values()))
    first["sha256"] = "0" * 64
    assert reject(check_quality, changed, shortlist)
    assets = {"run.py": HERE / "run.py", "host-budget-launcher": HERE / "host-budget-launcher",
              "focused_serving.py": SEGMENTED / "focused_serving.py", "cache_control.py": BASE / "focused_serving.py",
              "verify_uploads.py": SEGMENTED / "verify_uploads.py", "shortlist-result.json": shortlist_path}
    return dict(asset_sha256={name: digest(path) for name, path in assets.items()},
                launcher_environment_checked=launch_settings(), isolated_native_setting="MEMRA_INKLING_ROUTER_TOPK",
                parent_report_sha256=digest(SEGMENTED / "c1-trace.json"),
                mixed_marker_fixture="Archived selector kernel labels and calls combined with observed transfer windows.",
                missing_shortlist_launch_rejected=True, changed_reference_head_rejected=True)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
