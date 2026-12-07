"""Trace one client on the four histories after the same-load solo timings finish."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main(directory=HERE, graded=False):
    scaling = SHORT / "c4-q8-scaling"
    source = scaling / "c4-cold-experts.json"
    ref = json.loads(source.read_bytes())
    if ref["phase"] != "complete":
        return
    assert len(ref["solo"]) == 8 and ref["cache"] == "q8"
    assert ref["package_sha256"] == json.loads((scaling/"job.json").read_bytes())["package_sha256"]
    proof = json.loads((directory/"protocol-check.json").read_bytes())
    collector = module("kv_collector", BASE/"reconcile.py")
    assert proof["matched_gpu_markers"] == 8 and proof["changed_work_detected"]
    assert proof["driver_sha256"] == collector.sha(directory/"focused_serving.py")
    assert proof["scaling_driver_sha256"] == collector.sha(scaling/"focused_serving.py")
    retained = SHORT / "c4-deferred-retained"
    cold = module("cold_assets", SHORT/"c4-cold-expert-backing/reconcile_cold.py")
    trace = module("trace_assets", retained/"reconcile_deferred.py")
    assets = cold.assets(json.loads((BASE/"kv-serving.json").read_bytes()))
    assets.update(trace.trace_assets())
    assets.update({"focused_serving.py": directory/"focused_serving.py", "solo-reference.json": source,
                   "scaling.py": scaling/"focused_serving.py", "copy_loop.py": retained/"copy_loop.py"})
    if graded:
        prior = json.loads((HERE/"c1-trace.json").read_bytes())
        assert prior["phase"] == "complete" and prior["source_sha256"] == collector.sha(source)
        assert prior["package_sha256"] == json.loads((HERE/"job.json").read_bytes())["package_sha256"]
        assert proof["replayed_sessions"] == 16 and proof["timed_late_tokens"] == 480
        assert proof["forced_heads"] == 28 and proof["full_vocabulary"] == 200058
        sealed = json.loads((HERE/"files.json").read_bytes())
        assert all(collector.sha(path)==sealed[name] for name,path in assets.items() if name not in ("focused_serving.py","run.py"))
        evidence = SHORT.parent/"answer-path-quality/trajectories.json"
        assert collector.sha(evidence) == json.loads((BASE/"files.json").read_bytes())["trajectories.json"]
        assets["trajectories.json"] = evidence
    collector.reconcile_lane(directory, assets, "c1-trace", "c4-error")


if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
