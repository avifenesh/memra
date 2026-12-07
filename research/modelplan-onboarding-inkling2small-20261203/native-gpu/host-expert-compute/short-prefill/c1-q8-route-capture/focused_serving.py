"""Capture actual expert IDs in ordinary, single-user Layby decode and reconcile the work."""
import gzip
import json
from pathlib import Path
import time

import scaling
from extent_layout import layout
from projection_control import ProjectionAdmission
from serving_helpers import read, save, sha


class CaptureAdmission(ProjectionAdmission):
    def write(self, line):
        request = json.loads(line)
        if request.get('append') is True and len(request.get('tokens', [])) == 1 and request.get('max_tokens') == 1:
            request['capture_expert_routes'] = True
        return super().write(json.dumps(request))


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    ref = read(here/'solo-reference.json')
    ready_plan = read(here/'armed.json')
    baseline = read(here/'measured-solo.json')
    build = read(here/'cache-build.json')
    assert common['checkpoint'] == ref['checkpoint'] == baseline['checkpoint']
    assert common['gpu'] == baseline['gpu'] and baseline['quality']['measured_quality_preserved']
    assert baseline['reference_sha256'] == sha(here/'solo-reference.json') and baseline['cache'] == ref['cache'] == 'q8'
    parent = read(here/'parent-result.json')
    assert ref['parent_report_sha256'] == sha(here/'parent-result.json')
    policy_sha = sha(here/'expert-policy.json')
    assert policy_sha == parent['policy_sha256'] == read(here/'serving-reference.json')['policy_sha256']
    cases = {case['case']:case for case in baseline['rounds'][1]['cases']}
    assert baseline['rounds'][1]['arm'] == 'tuned' and list(cases) == ready_plan['cases']
    indexed = {m['case']:m for m in members}
    contexts, width = ready_plan['session_contexts'], ready_plan['workspace_rows']
    members = [dict(indexed[name],context=ctx) for name,ctx in zip(cases,contexts,strict=True)]
    dest = out / f'model-{time.time_ns()}'
    dest.mkdir()
    path = out/'solo-routes.json'
    report = dict(phase='loading',checkpoint=common['checkpoint'],gpu=common['gpu'],package_sha256=common['package_sha256'],
                  build=build,reference_sha256=sha(here/'measured-solo.json'),policy_sha256=policy_sha,cases={})
    save(path, report)
    with layout(here,dest,engine,loader,model) as physical:
        (dest/'runtime/cache-format').write_text('q8')
        with scaling.load_mixed(cfg,loader,model,physical,prices[str(width)],dest,width,contexts) as proc:
            assert sha(Path('/proc')/str(proc.pid)/'exe') == build['binary_sha256']
            ready=read(dest/'ready.json')['ready']
            assert ready['full_kv_format'] == ready['window_kv_format'] == 'q8_group32_f16_scale'
            assert ready['session_contexts'] == contexts and ready['fixed_experts'] == 6614
            assert read(dest/'overlay-build.json') == ref['overlay']
            client = CaptureAdmission(old.Options(proc,64,'overlap_gather',True,0),True)
            report['phase'] = 'capturing'
            for name, reference in cases.items():
                scaling.reset(sched,proc,members[0]['tokens'][0])
                records=[]
                states=[]

                def capture(p,slot,tokens,append,emit):
                    result=step(p,slot,tokens,append,emit)
                    output, _, done=result
                    assert append and emit and len(tokens)==len(output)==1
                    routes=done['expert_routes']
                    assert sorted(layer for layer, _ in routes)==list(range(48))
                    assert all(len(ids)==len(set(ids))==8 and all(type(i) is int and 0<=i<384 for i in ids) for _,ids in routes)
                    index=len(records)
                    expected=reference['steps'][index]
                    counters={key:done[key] for key in expected['counts']}
                    matched=(expected['position']==done['starting_position'] and expected['slot']==slot
                             and counters==expected['counts'])
                    records.append(dict(position=done['starting_position'],input=tokens[0],output=output[0],
                                        counts=counters,matches_archived_grant=matched,routes=sorted(routes)))
                    if index in (32,62):
                        state=sched.event(proc,memory_state=True)
                        assert state['event']=='memory_state'
                        states.append(state['borrowed_decode_bytes'])
                    return result

                folder=dest/name
                row=scaling.solo_burst(here,folder,sched,client,capture,members,{name:reference['generated_ids']},width,name)
                assert len(records)==63 and row['ids_match_control'] and row['generated_ids']==reference['generated_ids']
                assert len(states)==2 and states[0]==states[1]
                archive=out/(name+'-expert-routes.json.gz')
                archive.write_bytes(gzip.compress(json.dumps(records,separators=(',',':')).encode(),mtime=0))
                report['cases'][name]=dict(archive_sha256=sha(archive),grants=len(records),late_borrowed_bytes=states,
                    http_result_sha256=sha(folder/'http-result.json'),matched_prior_grants=sum(r['matches_archived_grant'] for r in records))
                save(path,report)
    report['phase']='complete'
    save(path,report)
