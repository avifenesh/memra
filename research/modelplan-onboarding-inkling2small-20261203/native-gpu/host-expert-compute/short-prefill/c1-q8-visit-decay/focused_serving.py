"""Measure causal expert retention on the qualified singleton projection path."""
import json
from functools import partial
from statistics import mean
import projection_control as control
from serving_helpers import read, save


class DecayedAdmission(control.ProjectionAdmission):
    def __init__(self,native,tuned,*,segmented):
        super().__init__(native,True)
        self.decay=tuned
        self.segmented_uploads=segmented

    def write(self,line):
        request=json.loads(line)
        if self.decay and request.get('append') is True and len(request.get('tokens',[]))==1 and request.get('max_tokens')==1:
            request['solo_visit_decay']=True
        return super().write(json.dumps(request))


def effects(activity):
    by_step={}
    for s in activity['steps']:
        key=(s['case'],s['position']);row=by_step.setdefault(key,{})
        assert s['arm'] not in row
        kernels=s['kernels_by_time']
        solo_calls=sum(k['calls'] for k in kernels if 'ink2g_solo_bf16_kernel<' in k['kernel'])
        shortlist=sum(k['calls'] for k in kernels if 'inkling_router_topk<' in k['kernel'])
        assert (solo_calls,shortlist)==(88,48)
        row[s['arm']]={k:s[k] for k in ('input','output','starting_positions','counters','wall_ms','kernel_ms','h2d_outside_kernels_ms','idle_ms')}
    assert len(by_step)==4
    summaries=[]
    for (case,position),pair in by_step.items():
        before,after=pair['stock'],pair['tuned']
        assert all(before[k]==after[k] for k in ('input','output','starting_positions'))
        assert all(before['counters'][k]==after['counters'][k] for k in ('kernel_launches','router_host_round_trips'))
        summaries.append(dict(case=case,position=position,control=before,candidate=after,
            fewer_bytes=before['counters']['expert_upload_bytes']-after['counters']['expert_upload_bytes']))
    return summaries


def run(here,out,*args):
    setting=read(here/'control-setting.json')
    parent_admission=control.ProjectionAdmission
    parent_burst=control.scaling.solo_burst
    parent_prices=control.projection_times

    def burst(here,folder,sched,client,step,members,ids,width,case):
        ranked=[]
        def measured(*step_args):
            result=step(*step_args);ranked.append(result[2]['ranked_visit_layers']);return result
        report=parent_burst(here,folder,sched,client,measured,members,ids,width,case)
        assert len(ranked)==63 and all(0<=n<=48 for n in ranked)
        if client.decay:
            assert ranked[:11]==[0]*11 and sum(ranked[-30:])>0,ranked
        else:
            assert ranked==[0]*63,ranked
        report['ranked_visit_layers']=ranked
        return report

    try:
        control.ProjectionAdmission=partial(DecayedAdmission,segmented=setting['segmented'])
        control.scaling.solo_burst=burst
        control.projection_times=effects
        control.run(here,out,*args)
    finally:
        control.ProjectionAdmission=parent_admission
        control.scaling.solo_burst=parent_burst
        control.projection_times=parent_prices
    path=out/'c1-trace.json';result=read(path);original=read(here/'prior-control.json')
    expected={c['case']:c for c in original['rounds'][1]['cases']}
    assert setting['control_report_sha256']==control.sha(here/'prior-control.json')
    assert original['rounds'][1]['arm']=='tuned' and original['quality']['measured_quality_preserved']
    for rnd in result['rounds']:
        for current in rnd['cases']:
            prior=expected[current['case']]
            assert current['generated_ids']==prior['generated_ids']
            for older,new in zip(prior['steps'],current['steps'],strict=True):
                assert (new['position'],new['slot'])==(older['position'],older['slot'])
                fields=older['counts'] if rnd['arm']=='stock' else ('kernel_launches','router_host_round_trips')
                assert all(older['counts'][k]==new['counts'][k] for k in fields)
                assert new['counts']['expert_cache_misses']+new['counts']['expert_cache_hits']==384
    result['control_setting']=setting
    result['residency_comparison']=result.pop('projection_comparison')
    result['late_traffic']=[dict(arm=r['arm'],mean_bytes=mean(step['counts']['expert_upload_bytes'] for c in r['cases'] for step in c['steps'][-30:])) for r in result['rounds']]
    save(path,result)
