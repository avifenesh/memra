"""Cross-check byte accounting on the archived synchronous fixture."""
import json
import math
import numpy as np
from physical_routes import HERE, SHORT, digest, load, price

fixture=SHORT/'kv-c4-k8v5/cache-retention/c4-retention-routes.npz'
old=load(SHORT/'device-read-bandwidth/weight-footprint.json');front=load(SHORT/'c4-q8-sharding/frontier.json')
assert digest(fixture)==old['source_sha256'][fixture.name]
with np.load(fixture,allow_pickle=False) as f:
    rows=f['rows'][f['indexes']].transpose(0,1,3,2,4).reshape(-1,63,48,32)[f['names'].tolist().index('synchronous')]
live=front['schedules']['decayed']['cases']['synchronous']['late_steps'];assert len(live)==30
records=[dict(expert_routes=list(enumerate(ids.tolist())),counters={'expert_upload_bytes':live[max(0,i-33)]['gpu_weight_bytes']}) for i,ids in enumerate(rows)]
layout=load(HERE/'weight-layout.json');rate=max(load(SHORT/'device-read-bandwidth/device-bandwidth.json')['median_read_GB_s'].values())
io=load(SHORT/'c4-q8-joint-shortlist/qualified-limits.json')['arms']['joint_shortlist_decay']['host_copy']['registered_host_copy_replay']['rate_GB_s']
result=price(records,layout,rate,io);avg=result['mean_per_step']
assert math.isclose(avg['distinct_expert_bytes']/1e9,old['four_distinct_expert_GB_per_step'],rel_tol=1e-13)
assert math.isclose(avg['unshared_expert_bytes']/1e9,old['four_repeated_rank_expert_GB_per_step'],rel_tol=1e-13)
assert math.isclose(avg['actual_host_upload_bytes']/1e9,old['scenarios']['decayed']['host_expert_GB_per_step'],rel_tol=1e-13)
assert math.isclose(result['future_aware_mean_host_bytes']['warm']/1e9,old['scenarios']['perfect_foresight_warm_slots']['host_expert_GB_per_step'],rel_tol=1e-13)
print(json.dumps(dict(fixture_sha256=digest(fixture),layout_sha256=digest(HERE/'weight-layout.json'),code_sha256=digest(HERE/'physical_routes.py'),
                      matched_metrics=['distinct expert bytes','per-rank expert bytes','actual host bytes on historical fixture','minimum host bytes with future-aware warm admission'],
                      scope='This replay checks the accounting implementation. The current serving result requires the new native route capture.'),indent=2))
