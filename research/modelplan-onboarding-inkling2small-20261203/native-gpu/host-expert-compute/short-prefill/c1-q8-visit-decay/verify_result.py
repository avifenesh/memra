"""Verify raw Layby turn timings, recorded bytes, active admission and full-vocabulary parity."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median


def read(path):return json.loads(path.read_bytes())


def verify(folder):
    path=folder/'c1-trace.json'; report=read(path)
    assert report['phase']=='complete' and report['cache']=='q8'
    assert [r['arm'] for r in report['rounds']]==['stock','tuned','tuned','stock']
    summaries=[];sources=[];originals={};root=folder/report['directory']
    for i,rnd in enumerate(report['rounds']):
        late=[];ttft=[];sizes=[];coverage=[]
        for case in rnd['cases']:
            name=case['case']; directory=root/f"{i}-{rnd['arm']}-{name}"
            client=directory/'http-result.json';identity=sha256(client.read_bytes()).hexdigest()
            assert identity==case['http_result_sha256'];raw=read(client)
            assert list(raw['users'])==[name] and raw['client_peak_inflight']==1
            user=raw['users'][name];arrivals=user['client_arrivals_s'];assert len(arrivals)==64 and all(a<=b for a,b in zip(arrivals,arrivals[1:]))
            assert case['ids_match_control'] and len(user['ids'])==64 and user['ids']==case['generated_ids']==originals.setdefault(name,user['ids'])
            late.append(arrivals[63]-arrivals[33]);ttft.append(user['ttft_s']);assert late[-1]==case['late_seconds'] and ttft[-1]==case['ttft_s']
            turns=[json.loads(line) for line in (directory/'turns.jsonl').read_text().splitlines()];(turn,)=[t for t in turns if 'session' in t]
            assert turn['session']==name and turn['client_output_ids']==user['ids'] and turn['client_arrivals_s']==arrivals and turn['ttft']==user['ttft_s']
            steps=case['steps']; ranked=case['ranked_visit_layers']; assert len(steps)==len(ranked)==63
            if rnd['arm']=='stock':assert ranked==[0]*63
            else:assert ranked[:11]==[0]*11 and all(0<=n<=48 for n in ranked) and sum(ranked[-30:])>0
            sizes.extend(z['counts']['expert_upload_bytes'] for z in steps[-30:]);coverage.extend(ranked[-30:])
            sources.append(dict(case=name,round=i,http_sha256=identity,turns_sha256=sha256((directory/'turns.jsonl').read_bytes()).hexdigest()))
        assert len(sizes)==120 and 120/sum(late)==rnd['late_tok_s'] and median(ttft)==rnd['median_ttft_s']
        summaries.append(dict(arm=rnd['arm'],tok_s=120/sum(late),median_ttft_s=median(ttft),mean_bytes=mean(sizes),mean_ranked_layers=mean(coverage)))
    assert len(originals)==4 and len(sources)==16
    q=report['quality'];assert q['measured_quality_preserved'] and q['archived_heads_match'] and q['archived_answers_match'] and q['exact_http_paths']
    assert len(q['heads'])==28 and all(v['fp32_exact'] and v['max_abs']==0 for v in q['heads'].values())
    assert q['uncertain_heads']==q['exact_uncertain_heads']==10
    assert all(p['same_ids'] for p in report['matched_pairs'])
    activity=report['residency_comparison'];assert len(activity)==4
    for mark in activity:
        ref,tuned=mark['control'],mark['candidate']; assert all(ref[k]==tuned[k] for k in ('input','output','starting_positions'))
        assert ref['counters']['expert_upload_bytes']-tuned['counters']['expert_upload_bytes']==mark['fewer_bytes']
    gains=[summaries[b]['tok_s']/summaries[a]['tok_s'] for a,b in ((0,1),(3,2))]
    reduced=[summaries[a]['mean_bytes']-summaries[b]['mean_bytes'] for a,b in ((0,1),(3,2))]
    return dict(package_sha256=report['package_sha256'],report_sha256=sha256(path.read_bytes()).hexdigest(),checkpoint=report['checkpoint'],
                control=report['control_setting'],rounds=summaries,paired_speedups=gains,mean_bytes_saved_by_order=reduced,
                eligible_for_speed_promotion=min(gains)>1,exact_heads=28,exact_uncertain_heads=10,verified_original_turn_files=len(sources),
                raw_http=sources,natural_grades=q['grades']['tuned'])
