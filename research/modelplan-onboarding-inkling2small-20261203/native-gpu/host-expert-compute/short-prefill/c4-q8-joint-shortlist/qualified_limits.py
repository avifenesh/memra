"""Reprice the C4 step budget using raw client verification and per-layer CUDA timings."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'decode-limits'))
from price import budget


def main():
    report=HERE/'c4-joint-shortlist.json'; raw=json.loads(report.read_bytes());h=json.loads((HERE/'http-verification.json').read_bytes());prices=json.loads((HERE/'joint-ceiling.json').read_bytes());v=json.loads((HERE/'c4-activity-verified.json').read_bytes());digest=sha256(report.read_bytes()).hexdigest();assert h['report_sha256']==v['report_sha256']==digest and v['trace_sha256']==prices['trace_sha256']
    chosen='joint_shortlist_decay';key='joint-to-'+chosen;rows=h['raw_http'][key];assert h['quality'][chosen]['measured_quality_preserved']
    current=raw['trials'][key]['rounds'];phase={}
    for arm in ('joint',chosen):
        samples=[s['counters'] for r in current if r['arm']==arm for s in r['decode_profile'][-30:]];assert len(samples)==60
        ms=prices['conditional_aggregate_tok_s'][arm]
        sums={k:mean(n.get(k,0) for n in samples) for k in ('expert_upload_bytes','pinned_retained_bytes','gathered_upload_bytes','pinned_retained_prepare_ns','gathered_prepare_ns')}
        result=budget(4,100,sums['expert_upload_bytes'],ms['kernels_only'],ms['registered_host_copy_replay'],prices['rates_GB_s']);result['mean_native_counters']=sums
        result['http']=[dict(late_aggregate_tok_s=r['continuation_aggregate_tok_s'],median_user_tok_s=r['continuation_median_tok_s_user'],median_ttft_s=r['ttft_p50_s']) for r in rows if r['arm']==arm];phase[arm]=result
    return dict(report_sha256=digest,trace_sha256=v['trace_sha256'],checkpoint=raw['checkpoint'],arms=phase,scope='Two orders of the direct crossover and two position-matched CUDA intervals per configuration. The encoded link and registered-bandwidth prices keep current bytes; the layer-wise overlap model retains current GPU durations. Host timers can overlap GPU work.')

if __name__=='__main__':print(json.dumps(main(),indent=2))
