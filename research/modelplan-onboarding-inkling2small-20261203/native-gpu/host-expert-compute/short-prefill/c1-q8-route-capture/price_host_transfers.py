"""Price the measured host-transfer service and empty CUDA intervals at C1."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / 'c4-q8-grouped-retained'))
from idle_by_stage import classify, events
sys.path.insert(0, str(SHORT / 'c4-q8-scaling'))
from route_budget import price_window


def read(path):
    return json.loads(path.read_bytes())


def analyze(folder, rate, proof_name):
    raw_path = folder / 'expert-windows.tsv.gz'
    source = read(folder / 'expert-window-source.json')
    assert sha256(raw_path.read_bytes()).hexdigest() == source['archive_sha256']
    raw = gzip.decompress(raw_path.read_bytes())
    assert sha256(raw).hexdigest() == source['extracted']
    report = read(folder / 'c1-trace.json')
    assert sha256((folder/'c1-trace.json').read_bytes()).hexdigest() == read(folder/proof_name)['report_sha256']
    assert report['activity']['activity_sha256'] == source['full']
    regions = {w['marker']: w for w in read(folder/'expert-windows.json')['windows']}
    history = events(raw)
    sources = {}
    for line in raw.decode().splitlines():
        fields = line.split('\t')
        if len(fields) == 8 and fields[-1] == 'memcpy' and fields[4] == '1':
            k = tuple(int(fields[i]) for i in (0,1,3,5))
            assert fields[6] in ('pageable','pinned') and k not in sources
            sources[k] = fields[6]
    groups = {}
    for step in report['activity']['steps']:
        idle = classify(step, history, sources, users=1)
        window = price_window(step, regions[step['marker']], history, {'registered': rate})
        transfers = [(size, hi-lo, source) for (lo,hi,stream,size), source in sources.items()
                     if step['start_ns'] <= lo < step['end_ns'] and size >= 4096]
        assert len(transfers) == window['upload_calls'] and sum(n for n,_,_ in transfers) == window['expert_bytes']
        pinned_bytes = sum(n for n,_,source in transfers if source == 'pinned')
        copy_ms = sum(dt for _,dt,_ in transfers)/1e6
        assert abs(copy_ms - window['weight_copy_ms']) < 1e-6
        link_ms = window['expert_bytes']/(rate*1e6)
        inter = idle['idle_by_stage_ms'].get('between_first_and_last_expert_copy',0)
        before = idle['idle_by_stage_ms'].get('before_first_expert_copy',0)
        groups.setdefault(step['arm'], []).append(dict(case=step['case'],position=step['position'],bytes=window['expert_bytes'],
            pinned_bytes=pinned_bytes,calls=len(transfers),active_weight_copy_ms=copy_ms,registered_weight_copy_ms=link_ms,
            possible_copy_service_reduction_ms=copy_ms-link_ms,pre_first_copy_idle_ms=before,inter_copy_idle_ms=inter,
            full_step_ms=step['wall_ms'],kernel_ms=step['kernel_ms'],overlap_ms=step['overlap_ms']))
    summary = {}
    for arm, samples in groups.items():
        assert len(samples)==4
        summary[arm] = {k:mean(s[k] for s in samples) for k in samples[0] if k not in ('case','position')}
        summary[arm]['observed_active_GB_s'] = summary[arm]['bytes']/summary[arm]['active_weight_copy_ms']/1e6
    return dict(checkpoint=report['checkpoint'],full_activity_sha256=source['full'], samples=groups, mean=summary)


if __name__ == '__main__':
    rate=read(SHORT/'c4-q8-joint-shortlist/joint-ceiling.json')['rates_GB_s']['registered_host_copy_replay']
    grouped=analyze(SHORT/'c1-q8-combined',rate,'http-verification.json')
    projected=analyze(SHORT/'c1-q8-solo-projections',rate,'original-client-check.json')
    for group,arm in ((grouped,'fields'),(grouped,'segments'),(projected,'stock')):
        assert [(r['case'],r['position'],r['bytes']) for r in group['samples'][arm]] == [(r['case'],r['position'],r['bytes']) for r in projected['samples']['tuned']]
    print(json.dumps(dict(registered_host_GB_s=rate,grouped_upload_experiment=grouped,projection_experiment=projected,
        scope='Four marked short-context decode grants in each arm, matched across both experiments by case, position and native expert bytes. Registered copy service uses a separately measured bulk transfer rate and omits packing and submission costs. Arm wall times include instrumentation.'),indent=2))
