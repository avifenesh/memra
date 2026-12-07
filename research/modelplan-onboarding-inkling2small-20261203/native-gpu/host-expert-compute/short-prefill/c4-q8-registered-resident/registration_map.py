"""Price registered EXL3 sources using independent prompt histories on the active placement."""
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path
import gzip
import json
import shutil
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
BASE = SHORT / 'kv-c4-k8v5'
PAGE = 4096


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def replay(routes, prices, slots, capacity, previous):
    source = SHORT / 'c1-q8-expert-residency/native'
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        paths = list(source.glob('*.rs')) + [SHORT / 'c4-q8-sharding/misses.rs', SHORT / 'c4-q8-grouped-retained/deferred_masks.rs']
        for path in paths:
            assert sha(path) == previous['source_sha256'][path.name]
            shutil.copy(path, work/path.name)
        for key, arr in [('routes', routes), ('prices', prices), ('slots', slots)]:
            arr.astype('<u4').tofile(work/key)
        for name, args in [('misses', ['routes','prices','slots','states']),
                           ('deferred_masks', ['routes','states','prices',str(capacity),'masks'])]:
            subprocess.run(['rustc','--edition=2024','--cfg','decayed','-A','dead_code','-O',name+'.rs','-o',name],cwd=work,check=True)
            subprocess.run(['./'+name,*args],cwd=work,check=True)
        states = np.fromfile(work/'states',np.uint8).reshape(routes.shape)
        flags = np.fromfile(work/'masks',np.uint8).reshape(routes.shape[:3])
    hist = np.zeros((len(routes), *prices.shape),np.uint32)
    counts = np.zeros((len(routes),63,3),np.int64)
    offsets = np.arange(48)[:,None]*384
    for case in range(len(routes)):
        for grant in range(63):
            ids = routes[case,grant] + offsets
            state = states[case,grant]
            mask = flags[case,grant,:,None]
            for col, pick in enumerate(((state>=2), (state==2)&((mask&2)!=0), (state==3)&((mask&1)!=0))):
                chosen = np.unique(ids[pick])
                counts[case,grant,col] = prices.ravel()[chosen].sum()
                if col==2 and grant>=33:
                    hist[case].flat[chosen] += 1
    return hist,counts


def make_map(prices, runs, files, placement, disk, training):
    sizes = prices.ravel().astype(np.int64)
    raw = runs.reshape(-1,2,3)
    assert np.all(raw[:,:,0] == raw[:,0:1,0]) and np.all(raw[:,:,2] > raw[:,:,1])
    assert np.array_equal(sizes[sizes>0], (raw[:,:,2]-raw[:,:,1]).sum(axis=1)[sizes>0])
    rounded = raw.copy(); rounded[:,:,1] = raw[:,:,1]//PAGE*PAGE; rounded[:,:,2] = (raw[:,:,2]+PAGE-1)//PAGE*PAGE
    charge = (rounded[:,:,2]-rounded[:,:,1]).sum(axis=1)
    scores = training.sum(axis=0,dtype=np.int64).ravel() * sizes / charge
    scores[disk] = 0
    resident = np.zeros(prices.shape,bool)
    for layer, ids in enumerate(placement['device_resident_ids']): resident[layer,ids] = True
    assert np.array_equal(resident,prices==0)
    shard = {s['file']:s for s in placement['shards']}
    for expert in np.flatnonzero(scores):
        for f,a,b in raw[expert]:
            owner = shard[files[f]]; pos = bisect_right(owner['host_ranges'],[a,np.inf])-1
            assert pos>=0 and owner['host_ranges'][pos][0]<=a<b<=owner['host_ranges'][pos][1]<=owner['bytes']
    candidates = sorted(np.flatnonzero(scores).tolist(),key=lambda i:(-scores[i],i))
    tiers = {}
    for gib in (8,16,32):
        selection=[]; total=0
        for expert in candidates:
            if total+charge[expert] <= gib<<30:
                selection.append(expert); total+=int(charge[expert])
        merged=[]
        for f,a,b in sorted(tuple(map(int,r)) for i in selection for r in rounded[i]):
            if merged and merged[-1][0]==f and a<=merged[-1][2]: merged[-1][2] = max(merged[-1][2],b)
            else: merged.append([f,a,b])
        locked=sum(b-a for f,a,b in merged)
        assert 0 < locked <= total <= gib<<30
        tiers[str(gib)] = dict(selected_experts=selection,locked_bytes=locked,registration_calls=len(merged))
    return tiers


def run():
    prompt = BASE/'prompt-grants/prompt-routes.txt'; meta = BASE/'prompt-grants/schedules.json.gz'
    schedule=json.loads(gzip.decompress(meta.read_bytes())); assert sha(prompt)==schedule['source_sha256'][prompt.name]
    rows=np.loadtxt(prompt,dtype=np.uint16).reshape(-1,48,8); assert len(rows)==sum(schedule['lengths']) and rows.max()<384
    histories=np.split(rows,np.cumsum(schedule['lengths'])[:-1]); train=[i for i in range(len(histories)) if i not in schedule['c4_slots']]
    assert train==[0,5,6,7] and schedule['c4_slots']==[1,2,3,4]
    starts=[[(len(histories[i])-63)*q//3 for i in train] for q in range(4)]
    calibration=np.stack([np.stack([histories[i][b:b+63] for i,b in zip(train,begin,strict=True)],axis=2).reshape(63,48,32) for begin in starts])
    inp=BASE/'cache-retention/c4-retention-routes.npz'; prev=read(SHORT/'c4-q8-host-packs/route-fixture-check.json'); assert sha(inp)==prev['fixture_sha256']
    with np.load(inp,allow_pickle=False) as f:
        test=f['rows'][f['indexes']].transpose(0,1,3,2,4).reshape(-1,63,48,32);prices=f['host_bytes'];slots=f['slots'];names=f['names'].tolist()
    slab=read(BASE/'kv-serving.json')['arms']['q8']['ready']['shared_expert_upload_bytes']; assert slab==schedule['stage']
    hist, counters=replay(np.concatenate([calibration,test]),prices,slots,slab,prev)
    want=['expert_upload_bytes','pinned_retained_bytes','gathered_upload_bytes']; sync=names.index('synchronous')
    assert counters[4+sync].tolist()==[[r['fixture_bytes'][key] for key in want] for r in prev['grant_comparison']]
    whole=read(BASE/'extent-backing/whole.json'); geometry=BASE/'extent-backing/expert-ranges.npz'; assert whole['geometry_sha256']==sha(geometry)
    placement=SHORT/'c4-shard-backing/candidate/placement.json'; placement_data=read(placement)
    assert placement_data['revision']==schedule['checkpoint']==prev['checkpoint']==whole['checkpoint']
    assert [schedule['cases'][i] for i in train]==whole['training_prompts']
    with np.load(geometry,allow_pickle=False) as g:
        tiers=make_map(prices,g['runs'],g['files'].tolist(),placement_data,[l*384+e for l,e in whole['disk_backed_experts']],hist[:4])
    result=dict(checkpoint=schedule['checkpoint'],candidate_sizes_sha256=sha256(prices.astype('<u4').tobytes()).hexdigest(),page_bytes=PAGE,maps=tiers)
    assert result['candidate_sizes_sha256']=='14bd0b91a7b47e60ff7b009b6dd6cb5b2bb15e01aba71e127d7ecc502e80440f'
    weights=hist.astype(np.int64)*prices; totals=weights.reshape(len(hist),-1).sum(axis=1);assert np.all(totals>0)
    reports={}
    for gib,m in tiers.items():
        direct=weights.reshape(len(hist),-1)[:,m['selected_experts']].sum(axis=1); fraction=direct/totals
        reports[gib]=dict(experts=len(m['selected_experts']),locked_bytes=m['locked_bytes'],registration_calls=m['registration_calls'],training_fraction=(direct[:4].sum()/totals[:4].sum()),synchronous_fraction=fraction[4+sync],staggered_fraction=fraction[4+names.index('staggered')],heldout_median_fraction=float(np.median(fraction[4:])),heldout_min_fraction=float(fraction[4:].min()),heldout_max_fraction=float(fraction[4:].max()),synchronous_direct_GB_per_step=direct[4+sync]/30/1e9,synchronous_temporary_GB_per_step=totals[4+sync]/30/1e9)
    def save(name,data):
        path=HERE/name; temp=path.with_suffix('.pending');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)
    save('registration-map.json',result)
    save('calibration.json',dict(checkpoint=result['checkpoint'],inputs={p.name:sha(p) for p in [geometry,placement,prompt,meta,inp]},map_sha256=sha(HERE/'registration-map.json'),training_cases=whole['training_prompts'],evaluation_cases=whole['evaluation_prompts'],training_window_starts=starts,late_grants=30,scenario_names=names,synchronous_verified_counters=63*3,tiers=reports,scope='Ranking uses only temporary waves on four independent prompt histories replayed in 63-step four-user windows. The 33 held-out schedules share four decode trajectories. Fractions count only entire selected RAM-backed experts. The fixture matches the historical replay byte counts, while the live winner has different routes. Direct copies still consume PCIe bandwidth.'))
    print(json.dumps(reports,indent=2))


if __name__=='__main__': run()
