"""Stage the Q8 expert-transfer crossover from the measured six-shape run."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0,str(SHORT/"c4-cold-router"))
from reconcile_router import BASE, COLD, PROJECTIONS, RETAINED, module


def main(directory=HERE, native=BASE, http=RETAINED/"heldout_http.py"):
    collector = module("kv_collector",BASE/"reconcile.py")
    cold = module("cold_layout",COLD/"reconcile_cold.py")
    trace = module("trace_assets",RETAINED/"reconcile_deferred.py")
    previous = SHORT/"c4-q8-projections"
    report = previous/"c4-cold-router.json"
    prior = json.loads(report.read_bytes())
    assert prior["phase"]=="complete" and prior["quality"]["six_shapes"]["measured_quality_preserved"]
    assert prior["package_sha256"]==json.loads((previous/"job.json").read_bytes())["package_sha256"]
    proof = json.loads((directory/"protocol-check.json").read_bytes())
    assert proof["driver_sha256"]==collector.sha(directory/"focused_serving.py")
    assert proof["heldout_http_sha256"]==collector.sha(http) and proof["negative_cases"] >= 3
    inputs = cold.assets(json.loads((BASE/"kv-serving.json").read_bytes()))
    inputs.update(trace.trace_assets())
    inputs.update({
        "focused_serving.py":directory/"focused_serving.py","q8-transfer-reference.json":report,
        "heldout_http.py":http,
        "cache_control.py":BASE/"focused_serving.py","visit_serving.py":BASE/"visit_serving.py",
        "cache-build.json":native/"cache-build.json","visit-retention.native":native/"visit-retention.native",
        "cold-result.json":COLD/"c4-cold-experts.json","router-plan.json":PROJECTIONS/"shape-coverage.json",
        "projection-plan.json":PROJECTIONS/"projection-plan.json","projection_trial.py":PROJECTIONS/"projection_trial.py",
        "grant_profiles.py":BASE/"grant_profiles.py","copy_loop.py":RETAINED/"copy_loop.py",
        "trajectories.json":SHORT.parent/"answer-path-quality/trajectories.json"})
    sealed = json.loads((previous/"files.json").read_bytes())
    replaced={"focused_serving.py","run.py","heldout_http.py","q8-transfer-reference.json"}
    if native != BASE:
        build=json.loads(inputs["cache-build.json"].read_bytes())
        assert build["baseline_binary_sha256"]==prior["build"]["binary_sha256"]
        assert build["parent_commit"]==prior["build"]["native_commit"]
        assert collector.sha(inputs["visit-retention.native"])==build["binary_sha256"]
        assert build["test_log_sha256"]==collector.sha(native/"tests.log")
        replaced.update(("cache-build.json","visit-retention.native"))
    assert all(collector.sha(path)==sealed[name] for name,path in inputs.items() if name not in replaced)
    collector.reconcile_lane(directory,inputs,"c4-transfer","c4-error")


if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
