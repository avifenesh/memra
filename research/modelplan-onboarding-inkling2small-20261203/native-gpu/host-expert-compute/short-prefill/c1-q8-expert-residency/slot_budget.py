"""Solve the minimum future-aware reads when borrowed slots may move between equal-width layers."""
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import mean
import sys
from study import captured_cases,frozen_cases,load_layouts,min_reads,read

HERE=Path(__file__).resolve().parent


def allocate(curves,original):
    # Within a width class one retained slot costs exactly one unit of budget. Keep
    # native base slots in place, match the total, then select a minimum-movement tie.
    budget=sum(original); states={0:(0,0)};backs=[]
    for costs,prior in zip(curves,original,strict=True):
        next_values={}; parents={}
        for spent,(cost,moves) in states.items():
            for n,reads in costs.items():
                used=spent+n
                if used>budget:break
                value=(cost+reads,moves+abs(n-prior))
                if used not in next_values or value<next_values[used]:
                    next_values[used]=value;parents[used]=n
        states=next_values;backs.append(parents)
    total=budget;chosen=[]
    for parents in reversed(backs):
        n=parents[total];chosen.append(n);total-=n
    assert total==0
    return list(reversed(chosen)),states[budget][0]


def check():
    curves=[{1:7,2:4,3:1},{0:6,1:4,2:1},{1:3,2:2,3:0}]
    for base in product(*curves):
        best=min((sum(c[n] for c,n in zip(curves,choice)),sum(abs(x-y) for x,y in zip(choice,base)))
                 for choice in product(*curves) if sum(choice)==sum(base))
        slots,cost=allocate(curves,base)
        assert (cost,sum(abs(x-y) for x,y in zip(slots,base)))==best
    return 27


def bounds(host,tiers,cases,tier):
    base=tiers[0];prior=tiers[tier];sizes=[max(v) for v in host]
    groups=defaultdict(list)
    for i,size in enumerate(sizes):groups[size].append(i)
    assert len(groups)==2
    curves={}; pooled={}
    for i,cap in enumerate(prior):
        routes={name:[{e for e in row[i] if host[i][e]} for row in sample['routes'][-30:]] for name,sample in cases.items()}
        maximum=max(cap,max(len(set().union(*trace)) for trace in routes.values()))
        curves[i]={name:{n:min_reads(trace,n,warm=True) for n in range(base[i],maximum+1)} for name,trace in routes.items()}
        pooled[i]={n:sum(curves[i][name][n] for name in routes) for n in range(base[i],maximum+1)}
    def optimal(costs):
        plan=prior.copy()
        for size,layers in groups.items():
            positions,cost=allocate([costs[i] for i in layers],[prior[i] for i in layers]); assert cost==sum(costs[i][n] for i,n in zip(layers,positions,strict=True))
            for i,n in zip(layers,positions,strict=True):plan[i]=n
        assert sum(n*w for n,w in zip(plan,sizes,strict=True))==sum(n*w for n,w in zip(prior,sizes,strict=True))
        return plan
    common=optimal(pooled);summary={}
    for name,case in cases.items():
        costs={i:v[name] for i,v in curves.items()};best=optimal(costs)
        price=lambda caps:sum(costs[i][n]*sizes[i] for i,n in enumerate(caps))/30
        unchanged,pooled_bytes,personal=map(price,(prior,common,best))
        assert personal<=min(unchanged,pooled_bytes)
        summary[name]=dict(native_allocation_min_bytes=unchanged,pooled_allocation_min_bytes=pooled_bytes,
                           per_case_allocation_min_bytes=personal,per_case_slots=best)
    av={key:mean(case[key] for case in summary.values()) for key in ('native_allocation_min_bytes','pooled_allocation_min_bytes','per_case_allocation_min_bytes')}
    assert av['pooled_allocation_min_bytes']<=av['native_allocation_min_bytes']
    return dict(tier=tier,fixed_base_slots=sum(base),borrowed_slots=sum(prior)-sum(base),pooled_slots=common,
                pooled_redistributed_slots=sum(abs(a-b) for a,b in zip(common,prior,strict=True))//2,cases=summary,mean=av)


def main(live):
    tested=check();layouts,revision=load_layouts();cases=captured_cases() if live else frozen_cases()
    earlier=read(HERE/('live-results.json' if live else 'frozen-results.json'));assert revision==earlier['checkpoint']
    results={}
    for name in ('stock','adaptive339'):
        host,tiers,_=layouts[name];results[name]=[]
        for tier in sorted({v['tier'] for v in cases.values()}):
            cohort={case:v for case,v in cases.items() if v['tier']==tier};row=bounds(host,tiers,cohort,tier)
            for case,detail in row['cases'].items():assert detail['native_allocation_min_bytes']==earlier['cases'][case]['layouts'][name]['future_aware_warm_mean_bytes']
            results[name].append(row)
    return dict(checkpoint=revision,source=earlier['source'],tiny_exhaustive_allocations=tested,results=results,
                scope='Optimistic lower bounds for 30-grant singleton windows. Fixed experts and per-layer base slots remain in place, the total number and byte cost of borrowed slots in each expert-width class are preserved, and retention knows future routes with optimally preloaded slots. The pooled placement is optimized in-sample; individual placements may vary by request. Neither is a deployable calibrated placement or a speed measurement.')

if __name__=='__main__':
    if sys.argv[1:] not in (['frozen'],['live']):raise SystemExit('expected frozen or live')
    print(json.dumps(main(sys.argv[1]=='live'),indent=2))
