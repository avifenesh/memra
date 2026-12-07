"""Run the qualified CPU assignments under the sponsored serving benchmark lease."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0,str(SHORT/"c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    qualification = HERE/"linux-qualification.json"
    if not qualification.is_file():
        return
    collector = module("cpu_shard_collector",BASE/"reconcile.py")
    def read(path):
        return json.loads(path.read_bytes())
    plan,fields,build,control,q = [read(p) for p in (HERE/"assignments.json",HERE/"fields.json",HERE/"build.json",
        SHORT/"c4-q8-scaling/c4-cold-experts.json",qualification)]
    assert control["phase"] == "complete" and control["quality_preserved"]
    assert build["commit"] == control["build"]["native_commit"]
    assert q["phase"] == "complete" and q["checkpoint"] == build["checkpoint"] == fields["revision"] == plan["checkpoint"]
    assert q["field_manifest_sha256"] == collector.sha(HERE/"fields.json")
    assert q["driver_sha256"] == collector.sha(HERE/"run.py") and fields["assignments_sha256"] == collector.sha(HERE/"assignments.json")
    assert collector.sha(HERE/"native.so") == build["native_sha256"] and collector.sha(HERE/"probe.so") == build["probe_sha256"]
    assert q["cases"].keys() == plan["cases"].keys()
    for label,pos in plan["cases"].items():
        case = q["cases"][label]
        step = next(s for s in plan["steps"] if s["position"] == pos)
        assert case["position"] == pos and case["matching_words_each_arm"] == step["rank_products"]*4608
        assert case["H2D_saved_bytes"] == step["saved_H2D_bytes"] and case["worker_profiles"]
    previous = SHORT/"sharding/host-schedule"
    assert collector.sha(previous/"previous.so") == read(previous/"build.json")["previous_avx512_sha256"]
    assets = {name:HERE/name for name in ("run.py","assignments.json","fields.json","native.so","probe.so","build.json")}
    assets.update({name:previous/name for name in ("heldout-fixture.json","heldout-captures.npz",
                                                  "bench.py","weights.py","previous.so")})
    collector.reconcile_lane(HERE,assets,"cpu-shards","cpu-shards-error")


if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
