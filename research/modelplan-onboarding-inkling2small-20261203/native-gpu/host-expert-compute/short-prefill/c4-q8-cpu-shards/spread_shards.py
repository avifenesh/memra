"""Reallocate identical singleton CPU work across layers to reduce exposed execution time."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

from assign import native, sha, ROW_BYTES


def fit(sample, step, arm):
    votes = defaultdict(list)
    rows = Counter(e["layer"] for e in step["experts"])
    for trial in sample["raw"]:
        if f't{trial["threads"]}-p{trial["panels"]}' == arm and not trial["cold"]["major_faults"]:
            for layer,t in zip(sample["layer_ids"],trial["cold"]["layer_ns"],strict=True):
                votes[layer>=40,rows[layer]].append(t/1e6)
    tables = {}
    for deep in (False,True):
        points = [(0,0.)]+sorted((n,median(vals)) for (d,n),vals in votes.items() if d==deep)
        x,y = zip(*points)
        tables[deep] = np.interp(np.arange(x[-1]+1),x,np.maximum.accumulate(y)).tolist()
    return tables


def allocate(costs,total):
    best = {0:(0.,[])}
    for options in costs:
        after = {}
        for used,(sum_ms,counts) in best.items():
            for n,price in enumerate(options):
                key = used+n
                if key <= total and (key not in after or sum_ms+price < after[key][0]):
                    after[key] = (sum_ms+price,counts+[n])
        best = after
    return best[total]


def main(short,repo,output):
    lane=short/"c4-q8-cpu-shards"
    plan,traffic,bench,frontier=[json.loads(p.read_bytes()) for p in (lane/"assignments.json",lane/"layer-traffic.json",
        lane/"linux-qualification.json",short/"c4-q8-sharding/frontier.json")]
    assert bench["assignments_sha256"]==traffic["assignments_sha256"]==sha(lane/"assignments.json")
    fixture=short/"kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    assert sha(fixture)==plan["input_sha256"][fixture.name]
    with np.load(fixture,allow_pickle=False) as f:
        routes=f["rows"][f["indexes"]].transpose(0,1,3,2,4).reshape(-1,63,48,32)
        prices,caps,idx=f["host_bytes"],f["slots"],f["names"].tolist().index("synchronous")
    states,_=native(repo,plan["commit"],routes,prices,caps,True)
    assert sha256(states.tobytes()).hexdigest()==frontier["schedules"]["decayed"]["classified_routes_sha256"]
    cases={}
    steps={name:next(s for s in plan["steps"] if s["position"]==pos) for name,pos in plan["cases"].items()}
    for name,step in steps.items():
        donor,other=next((k,s) for k,s in steps.items() if k!=name)
        perf=bench["cases"][donor]
        arm=perf["cold_fastest"]["arm"]
        tables=fit(perf,other,arm)
        by_layer=Counter(e["layer"] for e in step["experts"])
        assert all(len(e["slots"])==1 for e in step["experts"])
        rate=traffic["registered_GB_s"]*1e6
        candidates, costs, reference=[],[],[]
        for layer,l in enumerate(traffic["cases"][name]):
            picks=routes[idx,step["position"]-1,layer]
            classifications=states[idx,step["position"]-1,layer]
            overlap=Counter(map(int,picks))
            eligible=sorted((int(e),rank) for rank,e in enumerate(picks) if overlap[int(e)]==1 and classifications[rank]==3)
            candidates.append(eligible)
            sizes=np.unique(prices[layer,prices[layer]>0])
            assert len(sizes)<=1
            volume=int(sizes[0]) if len(sizes) else 0
            previous=by_layer[layer]
            curve=tables[layer>=40]
            lengths=range(min(len(eligible),max(previous,len(curve)-1))+1)
            def price(n):
                # Always permit the original assignment, even where its layer width
                # exceeds the training position's measured range. Record those layers.
                cpu=curve[n] if n<len(curve) else curve[-1]+(n-len(curve)+1)*(curve[-1]-curve[-2])
                return max(cpu,(l["gpu_control_bytes"]-n*volume)/rate)+n*ROW_BYTES/rate
            costs.append([price(n) for n in lengths])
            reference.append(price(previous))
        selected=[]
        for lo,hi in ((0,40),(40,48)):
            total=sum(by_layer[l] for l in range(lo,hi))
            _,counts=allocate(costs[lo:hi],total)
            selected.extend(counts)
        proposal=[]
        for l,n in enumerate(selected):
            for e,rank in candidates[l][:n]:
                proposal.append(dict(layer=l,expert=e,slots=[rank],bytes=int(prices[l,e])))
        assert len(proposal)==step["rank_products"]
        assert sum(e["bytes"]-ROW_BYTES for e in proposal)==step["saved_H2D_bytes"]
        ideal=sum(min(opts) for opts in costs)
        cases[name]=dict(position=step["position"],fitted_from_position=other["position"],cpu_arm=arm,
            original_nonzero_layers=step["layers"],spread_nonzero_layers=sum(n>0 for n in selected),
            exact_rank_products=len(proposal),exact_saved_H2D_bytes=step["saved_H2D_bytes"],
            copy_only_control_ms=sum(t["gpu_control_bytes"] for t in traffic["cases"][name])/rate,
            predicted_original_ms=sum(reference),predicted_spread_ms=sum(opts[n] for n,opts in zip(selected,costs,strict=True)),
            predicted_unconstrained_ms=ideal,unconstrained_cpu_ranks=sum(opts.index(min(opts)) for opts in costs),
            fitted_cold_ms_by_rank_count=tables,original_layers_above_fitted_range=[
                l for l,n in by_layer.items() if n>=len(tables[l>=40])],
            spread_layers_above_fitted_range=[l for l,n in enumerate(selected) if n>=len(tables[l>=40])],experts=proposal)
    result=dict(checkpoint=plan["checkpoint"],source_sha256={p.name:sha(p) for p in
        (lane/"assignments.json",lane/"linux-qualification.json",lane/"layer-traffic.json")},cases=cases,
        scope="Frozen bypass-only single-rank assignments. For each position, the CPU cost curve is fitted "
              "only to the other measured position on the Linux CPU. Fixed counts per storage precision "
              "preserve exact rank and byte budgets. Simultaneous GPU weight transfer and CPU execution "
              "inside each layer; kernel and input-download time omitted. This changes assignments, not "
              "checkpoint or quantization. Alternative CPU and end-to-end times are predictions.")
    output.write_text(json.dumps(result,indent=2)+"\n")
    for name,case in cases.items():
        print(name,{k:v for k,v in case.items() if k.endswith("_ms") or k.endswith("_layers")},flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
