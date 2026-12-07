"""Submit and collect the four-user projection crossover with cold-expert backing."""

import fcntl
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
BASE = SHORT / "kv-c4-k8v5"
FOLD = SHORT / "c4-q5-fold"
PROJECTIONS = SHORT / "c4-q5-fold-projections"
COLD = SHORT / "c4-cold-expert-backing"
RETAINED = SHORT / "c4-deferred-retained"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    evidence = json.loads((COLD / "c4-cold-experts.json").read_bytes())
    parent = json.loads((BASE / "kv-serving.json").read_bytes())
    assert evidence["phase"] == parent["phase"] == "complete" and evidence["quality_preserved"]
    collector = module("kv_collector", BASE / "reconcile.py")
    cold = module("cold_assets", COLD / "reconcile_cold.py")
    trace = module("trace_assets", RETAINED / "reconcile_deferred.py")
    package = json.loads((PROJECTIONS / "files.json").read_bytes())
    build = json.loads((FOLD / "cache-build.json").read_bytes())
    assert (
        collector.sha(FOLD / "visit-retention.native")
        == build["binary_sha256"]
        == package["visit-retention.native"]
    )
    assert collector.sha(BASE / "focused_serving.py") == package["focused_serving.py"]
    assert collector.sha(PROJECTIONS / "projection-plan.json") == package["projection-plan.json"]
    proof = json.loads((HERE / "protocol-check.json").read_bytes())
    assert (
        proof["driver_sha256"] == collector.sha(HERE / "focused_serving.py")
        and proof["missing_router_dispatch_rejected"]
    )
    assets = cold.assets(parent)
    assets.update(trace.trace_assets())
    assets.update(
        {
            "focused_serving.py": HERE / "focused_serving.py",
            "cache_control.py": BASE / "focused_serving.py",
            "visit_serving.py": BASE / "visit_serving.py",
            "visit-retention.native": FOLD / "visit-retention.native",
            "cache-build.json": FOLD / "cache-build.json",
            "cold-result.json": COLD / "c4-cold-experts.json",
            "router-plan.json": PROJECTIONS / "shape-coverage.json",
            "projection-plan.json": PROJECTIONS / "projection-plan.json",
            "projection_trial.py": PROJECTIONS / "projection_trial.py",
            "grant_profiles.py": BASE / "grant_profiles.py",
            "copy_loop.py": RETAINED / "copy_loop.py",
            "trajectories.json": BASE.parents[1] / "answer-path-quality/trajectories.json",
        }
    )
    collector.reconcile_lane(HERE, assets, "c4-cold-router", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
