"""Price fixed-weight one-token decoding with the GPU and PCIe rates measured on this card."""
from pathlib import Path
from statistics import mean,median
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
ROOT=SHORT.parent
sys.path[:0]=[str(SHORT/'device-read-bandwidth'),str(SHORT/'c1-q8-segmented-projections')]
from weight_footprint import sizes,price,warm_miss_counts,digest,read
from profile_qualified import observed


def run():
    geometry=read(SHORT/'device-read-bandwidth/weight-footprint.json')
    hdr=ROOT/'pure-mel-q8/pure-mel-q8-package/header-bundle'; packed=ROOT/'mel-native-dense-blocks/all.json'; config=hdr/'config.json';ledger=SHORT/'c4-shard-backing/control/range-ledger.json'
    probe=SHORT/'device-read-bandwidth/device-bandwidth.json';rates=read(probe);vram=rates['median_read_GB_s']['1536MiB-4blocks_per_SM']
    weights=SHORT/'kv-c4-k8v5/cache-retention/c4-retention-routes.npz'; inputs=[ledger,packed,config,weights]
    assert all(geometry['source_sha256'][p.name]==digest(p) for p in inputs)
    full,dense,head,_=sizes(hdr,read(ledger),read(packed),read(config)['text_config']['unpadded_vocab_size']);assert (full==full[:,:1]).all()
    c1=SHORT/'c1-q8-segmented-projections';c4=SHORT/'c4-q8-joint-resident';solo=read(c1/'qualified-profile.json'); joint=read(c4/'paired-budget.json');pcie=joint['registered_GB_s'];assert pcie==solo['registered_rate_GB_s']
    one=observed(c1,pcie); single=[]
    for (case,pos),(window,step) in one.items():
        host=np.array([r['expert_bytes'] for r in window['layers']]);assert host.sum()==step['counters']['expert_upload_bytes']
        p=price(dense,head['upper_bytes'],(8*full[:,0])[None,:],host[None,:],vram,pcie)
        single.append(dict(case=case,position=pos,host_bytes=int(host.sum()),layer_local_ms=p['route_before_transfer_mean_ms'],perfect_overlap_ms=p['overlap_across_layers_mean_ms']))
    with np.load(weights,allow_pickle=False) as f:
        r=f['rows'][f['indexes']].transpose(0,1,3,2,4).reshape(-1,63,48,32)[:,33:];names=f['names'].tolist()
        stock=[set(np.flatnonzero(v==0)) for v in f['host_bytes']];slots=f['slots']
    policy=SHORT/'c4-q8-residency-frontier/disk/expert-policy.json'; disk=read(policy)
    qualification=SHORT/'c4-q8-residency-frontier/disk/disk-check.json'
    assert digest(policy)==read(qualification)['native_policy_sha256']
    expanded=SHORT/'c4-q8-adaptive-residency/static/mean_4GiB-policy.json'; large=read(expanded)
    arch=read(SHORT/'c4-q8-adaptive-residency/weight-ceiling.json');assert digest(expanded)==arch['source_sha256'][expanded.name]
    layouts={'qualified_426_slots':(stock,slots),'expanded_765_slots':(list(map(set,large['device_resident_ids'])),large['borrowed_decode_cache_slots'][-1]),
             'trial_680_donors_1106_slots':(list(map(set,disk['device_resident_ids'])),disk['borrowed_decode_cache_slots'][-1])}
    projections={k:[] for k in layouts}
    for name,grants in zip(names,r,strict=True):
        sets=[[set(ids.tolist()) for ids in grants[:,l]] for l in range(48)]
        expert=np.array([[len(ids)*full[l,0] for ids in path] for l,path in enumerate(sets)]).T.copy()
        for key,(fixed,caps) in layouts.items():
            host=np.array([np.array(warm_miss_counts([ids-fixed[l] for ids in path],int(caps[l])))*full[l,0] for l,path in enumerate(sets)]).T.copy()
            p=price(dense,head['upper_bytes'],expert,host,vram,pcie)
            if key=='expanded_765_slots':
                assert price(dense,head['upper_bytes'],expert,host,arch['nominal_VRAM_GB_s'],pcie)==arch['cases'][name]['measured_registered']
            projections[key].append(dict(scenario=name,host_GB_per_step=float(host.mean(axis=0).sum()/1e9),layer_local_tok_s=p['route_before_transfer_agg_tok_s'],perfect_overlap_tok_s=p['overlap_across_layers_agg_tok_s']))
    targets={k:{metric:median(v[metric] for v in rows) for metric in ('host_GB_per_step','layer_local_tok_s','perfect_overlap_tok_s')} for k,rows in projections.items()}
    physical=dict(checkpoint=joint['checkpoint'],gpu=rates['gpu'],device_stream_read_GB_s=vram,registered_host_copy_GB_s=pcie,solo_trace_steps=single,
        solo_weight_only_tok_s={k.removesuffix('_ms'):1000/mean(v[k] for v in single) for k in ('layer_local_ms','perfect_overlap_ms')},four_weight_only_median_tok_s=targets,four_scenarios=projections,
        current_four_kernel_ms=joint['mean_kernel_only_ms'],current_four_mean_host_GB=joint['mean_late_host_bytes']/1e9,current_four_copy_only_ms=joint['registered_copy_only_ms'],
        required_change_for_100=dict(min_kernel_ms_removed=joint['mean_kernel_only_ms']-40,min_host_MB_removed=(joint['mean_late_host_bytes']-pcie*40e6)/1e6),
        inputs={str(p.relative_to(ROOT)):digest(p) for p in [*inputs,probe,policy,qualification,expanded,c1/'qualified-profile.json',c4/'paired-budget.json',SHORT/'c4-q8-adaptive-residency/weight-ceiling.json']},
        scope='Weights-only timing uses measured sustained transfers, an ideal one-pass read of each distinct weight, full in-layer overlap and no KV reads, arithmetic, host packing, SSD wait, or launch cost. For C1 the transfers are taken from four live winner markers. C4 uses four historical held-out decoded conversations at 33 correlated offsets and a warm cache with perfect future routing knowledge; fixed experts and mutable capacities are those of the named real layouts. Cross-layer figures also remove route dependencies. These are short-context bandwidth scenarios, not attainable speed guarantees or universal physical maxima.')
    return physical


if __name__=='__main__':
    result=run();path=HERE/'bandwidth-target.json'; tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
    print(result['solo_weight_only_tok_s'],result['four_weight_only_median_tok_s'],result['required_change_for_100'])
