"""Reconcile four expert-product schedules with marked CUDA intervals and original HTTP receipts."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-grouped-retained'))
from idle_by_stage import classify,events


def read(path):return json.loads(path.read_bytes())

def main():
    report=read(HERE/'c4-products.json');assert report['phase']=='complete'
    region=read(HERE/'expert-windows.json');source=read(HERE/'expert-window-source.json');archive=HERE/'expert-windows.tsv.gz'
    data=gzip.decompress(archive.read_bytes());assert sha256(archive.read_bytes()).hexdigest()==source['archive_sha256'] and sha256(data).hexdigest()==source['extracted']
    assert report['activity']['activity_sha256']==region['source_activity_sha256']==source['full'] and region['activity_sha256']==source['extracted']
    lookup={}
    for row in data.decode().splitlines():
        fields=row.split('\t')
        if len(fields)==8 and fields[-1]=='memcpy' and fields[4]=='1':
            key=tuple(int(fields[i]) for i in (0,1,3,5));assert key not in lookup;lookup[key]=fields[6]
    history=events(data);steps=report['activity']['steps'];regions={w['marker']:w for w in region['windows']};arms={}
    for s in steps:
        arm=s['arm'];pos=str(s['position']);w=regions[s['marker']];assert w['arm']==arm and w['position']==s['position']
        summary=report['product_comparison'][pos][arm];assert summary['wall_ms']==s['wall_ms'] and summary['device_kernel_ms']==s['kernel_ms']
        shape=next(x for x in report['product_shapes'] if x['arm']==arm and x['position']==s['position']);assert sum(x['calls'] for x in shape['shapes'])==sum(summary['calls'].values())
        idle=classify(s,history,lookup);arms.setdefault(arm,[]).append(dict(position=s['position'],product_ms=summary['product_ms'],product_calls=sum(summary['calls'].values()),
            whole_grant_ms=s['wall_ms'],kernel_ms=s['kernel_ms'],exposed_h2d_ms=s['h2d_outside_kernels_ms'],idle_ms=idle['observed_idle_ms'],
            route_through_expert_reduction_ms=w['expert_intervals_ms'],idle_before_first_copy_ms=idle['idle_by_stage_ms'].get('before_first_expert_copy',0),
            idle_between_expert_copies_ms=idle['idle_by_stage_ms'].get('between_first_and_last_expert_copy',0)))
    assert all(len(v)==2 for v in arms.values()); means={a:{key:mean(r[key] for r in rows) for key in rows[0] if key!='position'} for a,rows in arms.items()}
    pairs={}
    for base,test in report['timed_pairs']:
        proof=read(HERE/f'{base}-{test}-verified.json');assert proof['archive_sha256']==sha256((HERE/f'verified-input-{base}-{test}.tar.gz').read_bytes()).hexdigest()
        assert proof['package_sha256']==report['package_sha256'] and proof['exact_heads']==28 and proof['matched_native_grants_per_order']==[30,30] and proof['measured_quality_preserved']
        pairs[test]=dict(control=base,late_gain_percent=proof['paired_late_gain_percent'],control_http_tok_s=[r['continuation_aggregate_tok_s'] for r in proof['raw_http'] if r['arm']==base],
            candidate_http_tok_s=[r['continuation_aggregate_tok_s'] for r in proof['raw_http'] if r['arm']==test],median_ttft_s=proof['median_ttft_s'],exact_heads=proof['exact_heads'])
    return dict(checkpoint=report['checkpoint'],package_sha256=report['package_sha256'],activity_sha256=source['full'],arms=arms,means=means,paired_http=pairs,
        scope='Short-context six-rule pinned baseline. Each mode has two marked CUDA steps with matching router work and token results. Instrumented wall time is reported separately from each crossover’s original four-client HTTP arrivals. The combined mode was paired against grouped products; comparison to separate products on the marked CUDA steps is descriptive.')

if __name__=='__main__':print(json.dumps(main(),indent=2))
