"""Price future-aware layer eviction against native traffic on the same decode grants."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'kv-c4-k8v5/cache-retention'))
from oracle import min_reads


def read(path):
    return json.loads(path.read_bytes())


def price(sample,layout,capacities,rate):
    assert len(sample)==30 and len(capacities)==48
    sizes=layout['expert_bytes_by_layer']
    masks=[int(x,16) for x in layout['host_expert_masks']]
    by_layer=[]
    for layer,(mask,capacity,size) in enumerate(zip(masks,capacities,sizes,strict=True)):
        visits=[]
        for record in sample:
            number,ids=record['routes'][layer]
            assert number==layer and len(set(ids))==len(ids)==8 and all(0<=i<384 for i in ids)
            visits.append({i for i in ids if mask>>i&1})
        warm=min_reads(visits,capacity,warm=True)*size
        cold=min_reads(visits,capacity,warm=False)*size
        by_layer.append(dict(layer=layer,capacity=capacity,expert_bytes=size,warm_bytes=warm,cold_bytes=cold))
    actual=sum(row['counts']['expert_upload_bytes'] for row in sample)
    warm=sum(layer['warm_bytes'] for layer in by_layer)
    cold=sum(layer['cold_bytes'] for layer in by_layer)
    assert warm<=actual and warm<=cold
    return dict(late_grants=len(sample),retained_slots=sum(capacities),measured_mean_bytes=actual/len(sample),
                future_aware_warm_mean_bytes=warm/len(sample),future_aware_cold_mean_bytes=cold/len(sample),
                ideal_max_avoidable_fraction=1-warm/actual,ideal_max_saved_link_ms=(actual-warm)/(len(sample)*rate*1e6),
                layer_totals=by_layer)


def analyze(folder=HERE):
    capture=read(folder/'solo-routes.json')
    layout=read(SHORT/'c4-q8-host-packs/weight-layout.json')
    budget=read(SHORT/'kv-c4-k8v5/slot-placement/restored/budget.json')
    source=SHORT/'retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json'
    policy=read(source)
    assert sha256(source.read_bytes()).hexdigest()==budget['policy_sha256']==capture['policy_sha256']
    assert capture['phase']=='complete' and capture['checkpoint']==layout['checkpoint']
    rate=read(SHORT/'c4-q8-joint-shortlist/joint-ceiling.json')['rates_GB_s']['registered_host_copy_replay']
    tiers=[policy['decode_cache_slots'],*policy['borrowed_decode_cache_slots']]
    capacities=dict(zip(budget['stock_tier_physical_bytes'],tiers,strict=True));cases={}
    for name,case in capture['cases'].items():
        assert case['matched_prior_grants']==case['grants']==63
        first,last=case['late_borrowed_bytes']; assert first==last and last in capacities
        data=(folder/(name+'-expert-routes.json.gz')).read_bytes();assert sha256(data).hexdigest()==case['archive_sha256']
        records=json.loads(gzip.decompress(data));assert len(records)==63
        assert all(a['position']+1==b['position'] and a['output']==b['input'] for a,b in zip(records,records[1:]))
        cases[name]=price(records[-30:],layout,capacities[last],rate)
    measured=mean(c['measured_mean_bytes'] for c in cases.values());warm=mean(c['future_aware_warm_mean_bytes'] for c in cases.values())
    return dict(checkpoint=capture['checkpoint'],package_sha256=capture['package_sha256'],registered_host_GB_s=rate,cases=cases,
                mean_observed_MB=measured/1e6,mean_future_aware_min_MB=warm/1e6,ideal_max_saved_link_ms=(measured-warm)/(rate*1e6),
                scope='Maximum traffic reduction for the observed fixed GPU placement and measured short-context slot tier, over each late 30-grant window. Eviction knows every future route, permits bypass on any miss and starts optimally warm. Link-time saving assumes the measured bulk rate and excludes CPU, kernel and scheduling costs.')
