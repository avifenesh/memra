"""Exercise the actual pack-cache request writer, warm-state reset, and C4 counter checks."""
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent

def check():
    path=HERE/'focused_serving.py'; tree=ast.parse(path.read_text()); tree.body=[i for i in tree.body if getattr(i,'name',None) in ('DecodeOptions','ColdHostPacks','check_staging','validate_rounds') or (isinstance(i,ast.Assign) and getattr(i.targets[0],'id',None)=='WORK')]
    body={'json':json,'mean':mean};exec(compile(tree,str(path),'exec'),body)
    writes=[];native=SimpleNamespace(proc=None,stdin=SimpleNamespace(write=writes.append));req={'decode_sessions':[[i,i+3] for i in range(4)]}
    for arm,transfer in [('grouped','overlap_gather_grouped_retained'),('host_packs','overlap_gather_cached_retained')]:
        for shortlist in (False,True):
            out=body['DecodeOptions'](native,arm,shortlist);out.write(json.dumps(req)); assert json.loads(writes[-1])==dict(req,joint_q8_attention=True,router_shortlist=shortlist,expert_wave_transfer=transfer)
            pre={'prefill_sessions':[[0,0,[4],True]]};out.write(json.dumps(pre));assert json.loads(writes[-1])==pre
    cap=body['DecodeOptions'](native,'host_packs',True,capture=True)
    cap.write(json.dumps(req));assert json.loads(writes[-1])['capture_expert_routes'] is True
    cap.write(json.dumps(pre));assert json.loads(writes[-1])==pre
    events=[];process=object()
    def event(client,**request):
        assert client is process;events.append(request)
        return dict(event='retained_host_packs',allocated_bytes=8192) if 'retained_host_pack_budget' in request else dict(event='done')
    wrapped=body['ColdHostPacks'](SimpleNamespace(event=event),process,10000,8192)
    for cmd in ({'decode_sessions':[[0,12]]},{'cold_decode_cache':True},{'cold_decode_cache':False}): assert wrapped.event(process,**cmd)=={'event':'done'}
    assert wrapped.resets==1 and events[2]=={'retained_host_pack_budget':10000} and len(events)==4
    source=HERE.parent/'c4-q8-joint-shortlist/c4-joint-shortlist.json';parent=json.loads(source.read_bytes());actual=parent['trials']['joint-to-joint_shortlist_decay']['rounds'][1:3]
    trial={'rounds':[deepcopy(actual[i]) for i in (0,0,1,1)]}
    for row,arm in zip(trial['rounds'],('grouped','host_packs','host_packs','grouped'),strict=True):
        row['arm']=arm
        if arm=='host_packs':
            for r in row['decode_profile'][-30:]:r['counters']['retained_host_hit_bytes']=r['counters']['pinned_retained_bytes']//4
    body['validate_rounds'](trial,'grouped','host_packs')
    zero=deepcopy(trial)
    for rnd in zero['rounds']:
        for grant in rnd['decode_profile']:
            grant['counters'].pop('retained_host_hit_bytes',None)
    body['validate_rounds'](zero,'grouped','host_packs')
    for field,value in (('retained_host_hit_bytes',1<<48),('expert_upload_bytes',0)):
        bad=deepcopy(trial);bad['rounds'][1]['decode_profile'][-1]['counters'][field]=value
        try:body['validate_rounds'](bad,'grouped','host_packs')
        except AssertionError:pass
        else:raise AssertionError(f'accepted invalid {field}')
    return dict(http_sha256=sha256((HERE/'heldout_http.py').read_bytes()).hexdigest(), runner_sha256=sha256((HERE/'run.py').read_bytes()).hexdigest(), driver_sha256=sha256(path.read_bytes()).hexdigest(), input_report_sha256=sha256(source.read_bytes()).hexdigest(),
                request_writes=len(writes),checked_grants=120,error_cases=2,cold_resets=wrapped.resets,
                scope='The same qualified route backs both replay arms. Candidate hit counters are synthetic here. The sponsored crossover measures native hit bytes.')

if __name__=='__main__':print(json.dumps(check(),indent=2))
