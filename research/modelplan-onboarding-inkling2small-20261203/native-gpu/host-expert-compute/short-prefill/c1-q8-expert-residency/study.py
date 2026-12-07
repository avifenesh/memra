"""Evaluate independently frozen expert placement and causal eviction on singleton routes."""
from array import array
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
CAPTURE=SHORT/'c1-q8-route-capture'
CACHE=SHORT/'kv-c4-k8v5/cache-retention'
FIXED=SHORT/'kv-c4-k8v5/fixed-residency'
STOCK=SHORT/'retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json'
POLICIES=('lru','four','decay','second_recent')
LAYERS=48
TOP=8
EXPERTS=384
assert sys.byteorder=='little'
sys.path.insert(0,str(CACHE))
from oracle import min_reads


def read(path):return json.loads(path.read_bytes())

def digest(path):return sha256(path.read_bytes()).hexdigest()

def load_layouts():
    stock=read(STOCK);physical=read(SHORT/'c4-q8-host-packs/weight-layout.json')
    sizes=physical['expert_bytes_by_layer'];tiers=[stock['decode_cache_slots'],*stock['borrowed_decode_cache_slots']]
    def host(fixed):
        assert len(fixed)==len(sizes)==LAYERS
        result=[]
        for ids,n in zip(fixed,sizes,strict=True):
            resident=set(ids);assert len(resident)==len(ids) and all(0<=e<EXPERTS for e in ids)
            result.append([0 if i in resident else n for i in range(EXPERTS)])
        return result
    original=host(stock['device_resident_ids']); signature=digest(STOCK)
    for mask,layer in zip(physical['host_expert_masks'],original,strict=True):
        assert int(mask,16)==sum(1<<i for i,n in enumerate(layer) if n)
    layouts={'stock':(original,tiers,signature)}
    heldout=read(SHORT/'descriptors/input.json')['members']
    for name,folder in [('swap98',FIXED),('swap680',FIXED/'mean')]:
        file=folder/'frozen-policy.json'; fit=read(file)
        assert fit['checkpoint']==physical['checkpoint'] and fit['policy_sha256']==signature
        assert len(fit['training_token_sha256'])==8 and set(fit['training_token_sha256'].values()).isdisjoint(v['token_sha256'] for v in heldout)
        proposed=[layer.copy() for layer in original]
        for i,add,remove in fit['moves']:
            assert proposed[i][add]>0 and proposed[i][remove]==0
            proposed[i][add],proposed[i][remove]=proposed[i][remove],proposed[i][add]
        assert len(fit['moves'])==int(name[4:]) and all(sorted(a)==sorted(b) for a,b in zip(original,proposed,strict=True))
        assert sha256(array('I',(e for layer in proposed for e in layer))).hexdigest()==fit['candidate_host_bytes_sha256']
        layouts[name]=(proposed,tiers,digest(file))
    folder=SHORT/'c4-q8-adaptive-residency/static'
    file=folder/'mean_4GiB-policy.json';expanded=read(file);cert=read(folder/'static.json')['arms']['mean_4GiB']
    assert cert['native_policy_sha256']==digest(file)==read(folder/'stage-check.json')['native_policy_sha256']
    assert cert['device_budget_delta']==0 and cert['borrowed_tier_offsets_and_payload_equal']
    expanded_tiers=[expanded['decode_cache_slots'],*expanded['borrowed_decode_cache_slots']]
    assert all(sum(b)-sum(a)==339 for a,b in zip(tiers,expanded_tiers,strict=True))
    layouts['adaptive339']=(host(expanded['device_resident_ids']),expanded_tiers,digest(file))
    return layouts,physical['checkpoint']


def captured_cases():
    report=read(CAPTURE/'solo-routes.json');budget=read(SHORT/'kv-c4-k8v5/slot-placement/restored/budget.json')
    assert report['phase']=='complete' and report['policy_sha256']==budget['policy_sha256']==digest(STOCK)
    assert report['reference_sha256']==digest(SHORT/'c1-q8-solo-projections/c1-trace.json')
    cases={}
    for name,proof in report['cases'].items():
        file=CAPTURE/(name+'-expert-routes.json.gz');assert digest(file)==proof['archive_sha256']
        a,b=proof['late_borrowed_bytes'];assert a==b and a in budget['stock_tier_physical_bytes']
        events=json.loads(gzip.decompress(file.read_bytes()));assert len(events)==proof['grants']==63
        assert all(s['position']+1==t['position'] and s['output']==t['input'] for s,t in zip(events,events[1:]))
        assert sum(e['matches_archived_grant'] for e in events)==proof['matched_prior_grants']
        for event in events:assert [i for i,_ in event['routes']]==list(range(LAYERS))
        cases[name]=dict(routes=[[ids for _,ids in e['routes']] for e in events],events=events,
                         tier=budget['stock_tier_physical_bytes'].index(b),route_sha256=digest(file))
    assert len(cases)==4
    return cases


def frozen_cases():
    # NumPy is needed only when importing the historical .npz fixture.
    import numpy as np
    file=CACHE/'c4-retention-routes.npz'; provenance=read(SHORT/'c4-shard-backing/decode-gather/fixture.json')
    layout=read(SHORT/'c4-q8-host-packs/weight-layout.json');assert digest(file)==layout['sources'][file.name]
    with np.load(file,allow_pickle=False) as archive:
        idx=archive['names'].tolist().index('synchronous');rows=archive['rows'][archive['indexes'][idx]]
        assert rows.shape==(63,4,48,8) and sha256(rows.transpose(0,2,1,3).astype('<u4').tobytes()).hexdigest()==provenance['route_sha256']
        return {case:dict(routes=rows[:,i].tolist(),events=None,tier=8,route_sha256=sha256(rows[:,i].tobytes()).hexdigest()) for i,case in enumerate(provenance['cohort'])}


def native_bytes(exe,layout_path,route_path,policy,count):
    result=subprocess.run([str(exe),str(layout_path),str(route_path),policy],check=True,capture_output=True)
    values=array('Q');values.frombytes(result.stdout); stride=LAYERS+3
    assert len(values)==count*stride
    return [dict(misses=values[i],fills=values[i+1],planner_ns=values[i+2],layer_bytes=values[i+3:i+stride].tolist()) for i in range(0,len(values),stride)]


def lower_bound(routes,host,caps):
    total=0
    for i,(layer,capacity) in enumerate(zip(host,caps,strict=True)):
        visits=[{expert for expert in step[i] if layer[expert]} for step in routes[-30:]]
        total+=min_reads(visits,capacity,warm=True)*max(layer)
    return total/30


def marked_windows():
    sys.path.insert(0,str(CAPTURE))
    from price_target import solo_windows
    hz=read(SHORT/'c4-q8-joint-shortlist/joint-ceiling.json')['rates_GB_s']['registered_host_copy_replay']
    profile=read(SHORT/'c1-q8-solo-projections/c1-trace.json')['activity']
    keys={(r['case'],r['position']):r for r in profile['steps'] if r['arm']=='tuned'}
    return {(w['case'],w['position']):(w,keys[w['case'],w['position']]) for w in solo_windows(hz)},hz


def main(live):
    native=HERE/'native'; revision,*lines=(native/'source.txt').read_text().splitlines()
    for line in lines:
        h,p=line.split();assert h==digest(native/Path(p).name)
    assert revision==(CAPTURE/'native.commit').read_text().strip()
    layouts,checkpoint=load_layouts(); cases=captured_cases() if live else frozen_cases()
    marked,rate=marked_windows();out={}
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp);exe=temp/'replay'; route_path=temp/'routes';layout_path=temp/'layout'
        subprocess.run(['rustc','--edition','2024','-C','opt-level=3',str(HERE/'replay.rs'),'-o',str(exe)],check=True)
        for name,case in cases.items():
            routes=case['routes'];assert len(routes)==63
            wire=array('H',(e for step in routes for layer in step for e in layer));route_path.write_bytes(wire.tobytes())
            measured=case['events']; entry=dict(route_sha256=case['route_sha256'],tier=case['tier'],layouts={});out[name]=entry
            for label,(host,tiers,src) in layouts.items():
                caps=tiers[case['tier']]; words=array('I',(x for layer in host for x in layer));words.extend(caps);layout_path.write_bytes(words.tobytes())
                current=dict(slots=sum(caps),future_aware_warm_mean_bytes=lower_bound(routes,host,caps),policies={});entry['layouts'][label]=current
                for policy in POLICIES:
                    rows=native_bytes(exe,layout_path,route_path,policy,len(routes)); late=rows[-30:];per_step=[sum(r['layer_bytes']) for r in rows]
                    avg=mean(per_step[-30:]);assert avg>=current['future_aware_warm_mean_bytes'] and all(r['fills']<=r['misses'] for r in rows)
                    arm=dict(mean_late_bytes=avg,mean_late_fills=mean(r['fills'] for r in late),mean_late_misses=mean(r['misses'] for r in late),
                             full_bytes=sum(per_step),median_planner_us=median(r['planner_ns'] for r in late)/1000);current['policies'][policy]=arm
                    if label=='stock' and policy=='lru':
                        control=per_step; control_layers=[r['layer_bytes'] for r in rows]
                        if measured:
                            matches=[n==e['counts']['expert_upload_bytes'] and r['misses']==e['counts']['expert_cache_misses'] for r,n,e in zip(rows,per_step,measured,strict=True)]
                            entry['baseline_matching_late_grants']=sum(matches[-30:]);entry['baseline_matching_all_grants']=sum(matches)
                            entry['measured_late_bytes']=mean(e['counts']['expert_upload_bytes'] for e in measured[-30:])
                            entry['matched_archived_grants']=sum(e['matches_archived_grant'] for e in measured)
                    arm['late_saved_bytes_vs_stock_lru']=mean(control[-30:])-avg
                    if live:
                        windows=[]
                        for (case_name,grant),(w,trace) in marked.items():
                            if case_name!=name:continue
                            index=grant-1; event=measured[index]; assert trace['input']==[[1,event['input']]] and trace['output']==[event['output']] and trace['starting_positions']==[event['position']]
                            matched=control_layers[index]==[l['expert_bytes'] for l in w['layers']]
                            projected=w['kernels_outside_routed_windows_ms']+sum(max(l['routed_kernels_ms'],n/(rate*1e6)) for l,n in zip(w['layers'],rows[index]['layer_bytes'],strict=True))
                            windows.append(dict(grant=grant,base_matches_all_48_layer_transfers=matched,scenario_step_ms=projected,layer_bytes=rows[index]['layer_bytes']))
                        arm['marked_steps']=windows
    summary={}
    for label in layouts:
        summary[label]={}
        for policy in POLICIES:
            arms=[v['layouts'][label]['policies'][policy] for v in out.values()];base=mean(v['layouts']['stock']['policies']['lru']['mean_late_bytes'] for v in out.values()); avg=mean(a['mean_late_bytes'] for a in arms)
            summary[label][policy]=dict(mean_late_MB=avg/1e6,paired_reduction_percent=100*(1-avg/base),
                cases_with_reduced_traffic=sum(a['late_saved_bytes_vs_stock_lru']>0 for a in arms),copy_service_saved_ms=(base-avg)/(rate*1e6))
    usable=bool(live and all(v['baseline_matching_late_grants']==30 and v['matched_archived_grants']==63 for v in out.values()) and
                all(w['base_matches_all_48_layer_transfers'] for v in out.values() for w in v['layouts']['stock']['policies']['lru']['marked_steps']))
    return dict(checkpoint=checkpoint,source='native Layby capture' if live else 'archived synchronous route fixture',native_revision=revision,
                workspace_native_sources={Path(k.split()[1]).name:k.split()[0] for k in lines},placement_inputs={k:v[2] for k,v in layouts.items()},
                link_GB_s=rate,usable_as_matched_traffic_forecast=usable,summary=summary,cases=out,
                scope='Four 63-grant singleton histories with independent sessions. Each replay starts with empty mutable slots at the specified late tier, prices real checkpoint expert bytes and protects all active ranks. Median planner timings include replay accounting and describe this CPU run. Policy forecasts on captured routes require all 120 late grants and 192 marked layer byte counts to match the serving trace. Fixed placements were fit on eight separate prompts. The 680-swap map has analytical layout evidence. Prefill, repacking, CPU wall time and end-to-end speed must be measured separately.')

if __name__=='__main__':
    if sys.argv[1:] not in (['frozen'],['live']):raise SystemExit('expected frozen or live')
    print(json.dumps(main(sys.argv[1]=='live'),indent=2))
