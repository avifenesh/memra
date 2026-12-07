"""Apply the new measured GPU schedule to the existing warm-retention route oracle."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def price(short):
    sys.path[:0]=[str(short/"device-read-bandwidth"),str(short/"c4-q8-adaptive-residency")]
    from weight_footprint import warm_miss_counts
    from retention_frontier import target_budget,summarize
    def read(p):return json.loads(p.read_bytes())
    root=short/"c4-q8-adaptive-residency"
    frontier=read(root/"rank-frontier.json")
    old=frontier["layouts"]["expanded"]
    geometry=read(short/"c4-q8-plane-uploads/plane-geometry.json")
    weights=[sum(map(sum,layer)) for layer in geometry["layer_bytes"]]
    assert geometry["checkpoint"]==frontier["checkpoint"]
    policy=root/"static/mean_4GiB-policy.json"
    assert sha256(policy.read_bytes()).hexdigest()==read(root/"static/static.json")["arms"]["mean_4GiB"]["native_policy_sha256"]
    layout=read(policy)
    caps=layout["borrowed_decode_cache_slots"][-1]
    fixture=short/"kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    assert sha256(fixture.read_bytes()).hexdigest()==frontier["fixture_sha256"] and sum(caps)==765
    with np.load(fixture,allow_pickle=False) as bank:
        routes=bank["rows"][bank["indexes"]].transpose(0,1,3,2,4).reshape(33,63,48,32)[:,33:]
        names=bank["names"].tolist()
    transfer=np.empty((33,48))
    for i,(name,history) in enumerate(zip(names,routes,strict=True)):
        for layer in range(48):
            fixed=set(layout["device_resident_ids"][layer])
            needed=[set(map(int,step))-fixed for step in history[:,layer]]
            transfer[i,layer]=sum(warm_miss_counts(needed,caps[layer]))*weights[layer]
        assert int(transfer[i].sum())==old["per_offset"][name]["warm_late_floor_bytes"]
    copy_ms=transfer/(30*frontier["registered_bandwidth_GB_s"]*1e6)
    def scenario(windows):
        work=np.mean([[v["routed_kernels_ms"] for v in w["layers"]] for w in windows],axis=0)
        outside=np.mean([w["kernels_outside_routed_windows_ms"] for w in windows])
        time_ms=outside+np.maximum(work,copy_ms).sum(axis=1)
        return dict(aggregate_tok_s=summarize(4000/time_ms),budget_for_100=target_budget(outside,work,copy_ms,40))
    control=scenario(read(short/"c4-q8-scaling/routed-layer-ceilings.json")["four_pageable_eight_projections"]["windows"])
    reference=old["modeled_eight_rule_ceiling_agg_tok_s"]["ideal_warm"]
    assert all(np.isclose(v,reference[k],rtol=1e-12) for k,v in control["aggregate_tok_s"].items())
    path=short/"c4-q8-grouped-retained/joint-ceiling.json"
    joint=scenario(read(path)["windows"]["joint"])
    return dict(checkpoint=frontier["checkpoint"],joint_cost_sha256=sha256(path.read_bytes()).hexdigest(),
                offsets=33,expanded_slots=765,previous=control,new_joint=joint,
                scope="GPU times averaged over two captured positions. Each offset uses its own per-layer mean bytes over "
                "30 late steps and an optimally prefilled future-aware cache. Transfers operate at measured registered bandwidth. "
                "An implementation must still pay scheduling and CPU costs. These offsets reuse four frozen prompts.")


if __name__=="__main__":
    print(json.dumps(price(Path(sys.argv[1])),indent=2))
