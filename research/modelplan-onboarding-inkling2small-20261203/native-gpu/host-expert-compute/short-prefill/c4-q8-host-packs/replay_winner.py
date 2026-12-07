"""Test whether the frozen route fixture can support a host pack forecast for the new winner."""
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'retained-host-packs'))
from arena import capacity


def sha(path): return sha256(path.read_bytes()).hexdigest()


def replay(revision, source):
    fixture=SHORT/'kv-c4-k8v5/cache-retention/c4-retention-routes.npz'
    prior=json.loads((SHORT/'c4-q8-sharding/frontier.json').read_bytes());assert sha(fixture)==prior['input_sha256'][fixture.name]
    with np.load(fixture,allow_pickle=False) as f:
        routes=f['rows'][f['indexes']].transpose(0,1,3,2,4).reshape(-1,63,48,32);prices,caps,names=f['host_bytes'],f['slots'],f['names'].tolist()
    base=SHORT/'c4-q8-joint-shortlist';path=base/'c4-joint-shortlist.json';report=json.loads(path.read_bytes());proof=json.loads((base/'http-verification.json').read_bytes())
    assert proof['report_sha256']==sha(path) and proof['quality']['joint_shortlist_decay']['measured_quality_preserved']
    got=next(r for r in report['trials']['joint-to-joint_shortlist_decay']['rounds'] if r['arm']=='joint_shortlist_decay')['decode_profile']
    assert len(got)==63
    planner=SHORT/'c4-q8-grouped-retained/deferred_masks.rs'; classify=SHORT/'c4-q8-sharding/misses.rs'
    with tempfile.TemporaryDirectory() as temp:
        w=Path(temp)
        for file in ('decode_slots.rs','decode_visits.rs','expert_waves.rs'):
            (w/file).write_bytes((source/file).read_bytes())
        (w/'misses.rs').write_bytes(classify.read_bytes());(w/'masks.rs').write_bytes(planner.read_bytes())
        for entry in ('misses','masks'):
            subprocess.run(['rustc','--edition=2024','--cfg','decayed','-A','dead_code','-O',w/(entry+'.rs'),'-o',w/entry],check=True)
        for name,array in (('routes',routes),('caps',caps),('prices',prices)):
            array.astype('<u4').tofile(w/name)
        subprocess.run([w/'misses',w/'routes',w/'prices',w/'caps',w/'states'],check=True)
        slab=json.loads((SHORT/'kv-c4-k8v5/kv-serving.json').read_bytes())['arms']['q8']['ready']['shared_expert_upload_bytes']
        subprocess.run([w/'masks',w/'routes',w/'states',w/'prices',str(slab),w/'flags'],check=True)
        states=np.fromfile(w/'states',np.uint8).reshape(routes.shape); flags=np.fromfile(w/'flags',np.uint8).reshape(routes.shape[:3])
        assert sha(w/'states')==prior['schedules']['decayed']['classified_routes_sha256']
    charge,slots=capacity(prices.ravel().tolist(),8<<30)
    results={}
    for scenario in ('synchronous','staggered'):
        idx=names.index(scenario);rows=[]
        for ids,owners,masks in zip(routes[idx],states[idx],flags[idx],strict=True):
            entries=[];total=0
            for layer,(tokens,classes,mask) in enumerate(zip(ids,owners,masks,strict=True)):
                for expert,cls in dict(zip(tokens.tolist(),classes.tolist(),strict=True)).items():
                    if cls not in (2,3): continue
                    size=int(prices[layer,expert]);total+=size
                    if cls==2 and mask&2: entries.append(('retained',(layer,expert),size))
                    if cls==3 and mask&1: entries.append(('gathered',(layer,expert),size))
            rows.append((entries,total))
        if scenario=='synchronous':
            validation=[]
            for index,((entries,total),step) in enumerate(zip(rows,got,strict=True)):
                n=step['counters']
                projected={'expert_upload_bytes':total}
                projected.update({field:sum(size for tag,_,size in entries if tag==family) for family,field in
                                  (('retained','pinned_retained_bytes'),('gathered','gathered_upload_bytes'))})
                observed={key:n.get(key,0) for key in projected}
                validation.append(dict(grant=index+1,positions=step['positions'],fixture_bytes=projected,
                                       measured_bytes=observed,matched=projected==observed))
        policies={}
        for policy in ('retained','gathered','both'):
            seen=set();live={size:OrderedDict() for size in slots};late=[]
            for entries,_ in rows:
                stats={'retained':0,'gathered':0}; hits={'retained':0,'gathered':0}
                for family,key,size in entries:
                    if policy not in (family,'both'): continue
                    stats[family]+=size; cache=live[size]
                    if key in cache: hits[family]+=size;cache.move_to_end(key)
                    elif key in seen:
                        if len(cache)==slots[size]: cache.popitem(last=False)
                        cache[key]=None
                    seen.add(key)
                late.append(dict(payload=stats,hits=hits))
            means={field:{tag:sum(s[field][tag] for s in late[-30:])/30 for tag in ('retained','gathered')} for field in ('payload','hits')}
            policies[policy]=dict(late_mean_bytes=means,late_total_hit_GB_per_grant=sum(means['hits'].values())/1e9)
        results[scenario]=policies
    return dict(qualified_report_sha256=sha(path),checkpoint=report['checkpoint'],fixture_sha256=sha(fixture),native_commit=revision,
                source_sha256={f.name:sha(f) for f in (*source.glob('*.rs'),classify,planner)},slots=slots,allocated_bytes=sum(slots[s]*charge[s] for s in slots),
                synchronous_checked_grants=len(validation),synchronous_matching_grants=sum(r["matched"] for r in validation),
                usable_as_production_forecast=all(r["matched"] for r in validation),grant_comparison=validation,cases=results,scope='The frozen Q8 route fixture is checked against 63 actual grants on total, pinned-retained and gathered bytes. Where the replay differs, reuse estimates apply only to the frozen routes. The actual host pack trial records hit bytes on the live routing history. Staggered uses the same four frozen histories at different offsets. The within-layer LRU simulation visits each expert in first route appearance and starts empty. It estimates reusable CPU packing bytes. PCIe uploads still occur in every arm.')


if __name__=='__main__': print(json.dumps(replay((HERE/'native.commit').read_text().strip(),Path(sys.argv[1])),indent=2))
