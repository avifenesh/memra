"""Compare per-worker CPU instructions and misses for the panel change at fixed width."""

import ctypes as ct
from hashlib import sha256
from pathlib import Path
import sys

from qualify import load_arrays
from run import bind, build_calls, configure, digest, read, save


def main(short, bench_root):
    host = configure(8)
    import numpy as np

    lane = short/"c4-q8-cpu-shards"
    original = read(lane/"linux-qualification.json")
    assert original["hardware"] == host and original["phase"] == "complete"
    assert Path("/sys/bus/event_source/devices/cpu_core/cpus").read_text().strip() == "0-7"
    heldout = short/"sharding/host-schedule"
    sys.path[:0] = [str(heldout),str(short/"retained-transfer/divergence")]
    import bench as abi
    from worker_counters import profile, EVENTS
    arrays = load_arrays(lane, bench_root)
    plan = read(lane/"assignments.json")
    fixture = read(heldout/"heldout-fixture.json")
    lib = bench_root/"cpu-expert-broadcast/fold-biased_sum.so"
    assert digest(lib) == original["native_sha256"]
    kernel = bind(lib,abi,True)
    workers = ct.CDLL(str((lane/"probe.so").resolve())).memra_thread_locations
    workers.argtypes, workers.restype = [ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_int)],ct.c_int
    tids,cpus = (ct.c_int*8)(),(ct.c_int*8)()
    assert workers(8,tids,cpus) == 8 and sorted(cpus) == host["team"]
    results = {}
    with np.load(heldout/"heldout-captures.npz",allow_pickle=False) as captures:
        for name,pos in plan["cases"].items():
            step = next(s for s in plan["steps"] if s["position"] == pos)
            calls,_,_ = build_calls(step,fixture,captures,arrays,abi)
            arms = {}
            for panels in (1,2):
                def execute():
                    for _,rows,desc,pairs,out in calls:
                        rc = kernel(desc,len(desc),pairs,len(pairs),rows.ctypes.data,len(rows),4608,2304,
                            1,8,4,fixture["gate_cap"],fixture["up_cap"],out.ctypes.data,panels)
                        assert rc == 0
                execute()
                assert sha256(b"".join(c[-1].tobytes() for c in calls)).hexdigest() == original["cases"][name]["oracle_output_sha256"]
                raw = profile({"P":("cpu_core",list(tids))},execute,12)
                observed = list(raw["teams"]["P"].values())
                counts = {e:sum(t[e]["count"] for t in observed) for e in EVENTS}
                fraction = min(t[e]["running_pct"] for t in observed for e in EVENTS)
                assert fraction >= 80 and counts["cycles"] > 0 and counts["instructions"] > 0
                arms[f"p{panels}"] = dict(raw=raw,minimum_counter_running_pct=fraction,
                    per_rank={k:n/(12*step["rank_products"]) for k,n in counts.items()},
                    ipc=counts["instructions"]/counts["cycles"],
                    runnable_ns=sum(t["runnable_ns"] for t in observed))
            results[name] = arms
    save(lane/"linux-pmu.json",dict(checkpoint=plan["checkpoint"],qualification_sha256=digest(lane/"linux-qualification.json"),
        cases=results,scope="Eight pinned Linux development P cores at the same CPU clock policy. "
              "Twelve complete assignments per arm with genuine checkpoint weights. Events include "
              "worker arithmetic and scheduling. Use the separate mirrored timing trials for speed."))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
