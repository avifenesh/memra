"""Collect fresh streamed requests before the profiler subscribes to the CUDA driver."""
import errno
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def deferred_probe(engine,package,out):
    with tempfile.TemporaryDirectory(prefix='probe-',dir=out) as tmp:
        d=Path(tmp);gate=d/'trace-start';os.mkfifo(gate)
        try:
            injection=engine.injection(d)
            exe=d/'check';subprocess.run(['g++','-std=c++17','-O2',package/'check_deferred.cpp','-I/usr/local/cuda/include','-L/usr/local/cuda/lib64/stubs','-lcuda','-o',exe],check=True,capture_output=True,timeout=60)
            p=subprocess.run([exe],env=dict(os.environ,**injection,MEMRA_CUPTI_DEFER=str(gate)),capture_output=True,text=True,timeout=30)
            if p.returncode:raise RuntimeError(f'CUDA probe exit {p.returncode}: {p.stderr[-700:]}')
            lines=(d/'activity.tsv').read_text().splitlines();host=(d/'host.tsv').read_text().splitlines()
            sizes=[int(row.split('\t')[5]) for row in lines if row.endswith('\tmemcpy') and row.split('\t')[4]=='1']
            measured=[row.split('\t') for row in lines if row.endswith('\tmemcpy') and row.split('\t')[4:6]==['1','16384']]
            if 16384 not in sizes or 8192 in sizes or lines[-1]!='# end\tdropped=0\tmalformed=0' or host[-1]!='# end' or not any(v.startswith('1\tmain\t') for v in host):
                raise ValueError('deferred CUDA activity/driver evidence differs')
            if not measured or any(len(row)!=8 for row in measured):
                raise ValueError('missing H2D source memory kind')
            return dict(verified=True,copy_sizes=sizes,h2d_source_kinds=sorted({row[6] for row in measured}))
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
            return dict(verified=False,error=str(e)[-900:])


def activate(proc,dest):
    gate=dest/'trace-start';end=time.monotonic()+30
    while time.monotonic()<end:
        if proc.poll() is not None:raise RuntimeError('native server exited before enabling CUPTI')
        try:fd=os.open(gate,os.O_WRONLY|os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno!=errno.ENXIO:raise
            time.sleep(.05);continue
        try:assert os.write(fd,b'T')==1
        finally:os.close(fd)
        break
    else:raise TimeoutError('native trace trigger timed out')
    while not (dest/'trace-start.active').is_file():
        if proc.poll() is not None or time.monotonic()>=end:raise RuntimeError('native CUPTI activation failed')
        time.sleep(.05)
    assert (dest/'activity.tsv').is_file() and (dest/'host.tsv').is_file()


def measure(client,tokens,width,stock):
    cmd=dict(tokens=tokens,append=False,prefill_chunk=16 if stock else width,reuse_staged_prefill=not stock,expert_major_prefill=not stock,segmented_uploads=not stock,max_tokens=12,ignore_eos=True,stream=True)
    if stock:cmd['host_prefill_max_uses']=0
    payload=json.dumps(cmd)+'\n';start=time.monotonic_ns();client.stdin.write(payload);client.stdin.flush();ids=[];stamps=[]
    for line in client.stdout:
        now=time.monotonic_ns();event=json.loads(line)
        if event['event']=='done':break
        if event['event']=='error':raise ValueError(event['message'])
        if event['event']!='token':raise ValueError(event['event'])
        stamps.append(now);ids.append(event['id'])
    else:raise RuntimeError('native worker exited during a streamed request')
    assert event['starting_position']==0 and event['prompt_tokens']==len(tokens) and ids==event['tokens'] and len(ids)==12 and stamps[-1]>stamps[0]>start
    counters=event['phase_counters'];assert counters['decode'].get('host_expert_pairs',0)==0
    return dict(tokens=ids,ttft_ms=(stamps[0]-start)/1e6,decode_tok_s=11e9/(stamps[-1]-stamps[0]),request_ms=(now-start)/1e6,input_tok_s_to_first_token=len(tokens)*1e9/(stamps[0]-start),counters=counters)


def paired(proc,options,choices,tokens,width,pairs,gold,save,common,dest):
    assert (dest/'trace-start.loaded').is_file() and not (dest/'trace-start.active').exists() and not (dest/'activity.tsv').exists() and not (dest/'host.tsv').exists()
    settings=[('stock16','single',False,0),*choices];results={};rejected={};orders=[]
    # Each arm runs once in every round. Counterbalance direction and rotate the middle round.
    for n,order in enumerate((settings,settings[3:]+settings[:3],settings[::-1])):
        orders.append([c[0] for c in order]);rows={}
        for name,mode,products,uses in order:
            if name in rejected:continue
            client=options(proc,pairs,mode,products,uses)
            try:r=measure(client,tokens,width,name=='stock16')
            except ValueError as e:
                if any(x in str(e) for x in ('does not provide batched expert copies','submit expert copy batch','requires expert-major prefill and warp layout')):rejected[name]=str(e);continue
                raise
            assert (r['counters']['prefill'].get('host_expert_pairs',0)>0)==(uses>0)
            r['reference_ids_equal']=r['tokens']==gold;rows[name]=r;results.setdefault(name,[]).append(r)
            save('timings',dict(common,round=n+1,orders=orders,rows=results,rejected=rejected,cupti_activated=False))
    assert not (dest/'activity.tsv').exists() and not (dest/'host.tsv').exists()
    metrics={name:{k:statistics.median(x[k] for x in runs) for k in ('ttft_ms','decode_tok_s','request_ms','input_tok_s_to_first_token')} for name,runs in results.items()}
    speedups={name:{ref:statistics.median(x['ttft_ms']/y['ttft_ms'] for x,y in zip(results[ref],runs)) for ref in ('stock16','single')} for name,runs in results.items()}
    summary=dict(common,orders=orders,rows=results,median=metrics,paired_ttft_speedup=speedups,rejected=rejected,cupti_activated=False);save('timings',summary);return summary

async def burst(client,sched,step,members,width):
    import asyncio
    import math
    native=sched.PrefillNative(client,step,width,width,True,fill_workspace=True)
    for slot in range(len(members)):sched.reset(client,slot)
    start=time.perf_counter()
    async def reader(slot,member):
        arrivals=[];sent=[]
        async def emit(ids):
            assert len(ids)==1;arrivals.append(time.perf_counter()-start);sent.extend(ids)
        ids,prefix,_=await native.generate(slot,0,member['tokens'],12,emit)
        assert prefix==0 and sent==ids and len(ids)==12 and arrivals[-1]>arrivals[0]>0
        return dict(case=member['case'],slot=slot,generated_ids=ids,first_s=arrivals[0],last_s=arrivals[-1],decode_tok_s=11/(arrivals[-1]-arrivals[0]))
    streams=await asyncio.gather(*(reader(i,m) for i,m in enumerate(members)));first=sorted(v['first_s'] for v in streams);wall=max(v['last_s'] for v in streams);pos=.95*(len(first)-1)
    assert sum(n*c for n,c in native.prompt_row_counts.items())==sum(len(i['tokens']) for i in members) and sum(n*c for n,c in native.batch_sizes.items())==11*len(members)
    return dict(ttft_p50_s=statistics.median(first),ttft_p95_s=first[math.floor(pos)]+(pos%1)*(first[math.ceil(pos)]-first[math.floor(pos)]),per_user_decode_p50_tok_s=statistics.median(v['decode_tok_s'] for v in streams),aggregate_output_tok_s=12*len(members)/wall,wall_to_last_s=wall,prefill=dict(native.prompt_counters),joint_decode=dict(native.shared_counters),streams=streams)


def concurrency(proc,options,sched,step,members,choices,solo,width,pairs,save,common):
    import asyncio
    viable=[c for c in choices if c[0]!='single' and c[0] in solo['rows'] and all(v['reference_ids_equal'] for v in solo['rows'][c[0]]) and solo['paired_ttft_speedup'][c[0]]['single']>1]
    if not viable:return
    best=min(viable,key=lambda c:solo['median'][c[0]]['ttft_ms']);control=choices[0];assert control[0]=='single'
    for cohort in (sorted(members,key=lambda m:len(m['tokens']))[:2],members):
        rounds=[]
        for order in ((control,best),(best,control)):
            rows={}
            for label,mode,products,uses in order:
                rows[label]=asyncio.run(burst(options(proc,pairs,mode,products,uses),sched,step,cohort,width))
                save(f'burst-{len(cohort)}',dict(common,arm=best[0],rounds=rounds,in_progress=rows,cupti_activated=False))
            changed=[v['case'] for v,w in zip(rows[control[0]]['streams'],rows[best[0]]['streams']) if v['generated_ids']!=w['generated_ids']]
            rounds.append(dict(order=[r[0] for r in order],rows=rows,changed_cases=changed))
        save(f'burst-{len(cohort)}',dict(common,arm=best[0],users=len(cohort),rounds=rounds,cupti_activated=False,paired_ttft_p95_speedup=statistics.median(r['rows'][control[0]]['ttft_p95_s']/r['rows'][best[0]]['ttft_p95_s'] for r in rounds)))
