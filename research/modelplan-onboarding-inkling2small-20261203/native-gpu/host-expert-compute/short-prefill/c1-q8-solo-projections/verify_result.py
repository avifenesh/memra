"""Independently reconstruct solo timing from raw Layby arrivals and verify matched GPU markers."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


def verify(folder):
    report_path = folder / 'c1-trace.json'
    report = json.loads(report_path.read_bytes())
    assert report['phase'] == 'complete'
    root = folder / report['directory']
    rounds, sources = [], []
    for i, row in enumerate(report['rounds']):
        durations, first = [], []
        for case in row['cases']:
            key = case['case']
            path = root / f"{i}-{row['arm']}-{key}" / 'http-result.json'
            raw = path.read_bytes(); identity = sha256(raw).hexdigest()
            assert identity == case['http_result_sha256']
            result = json.loads(raw); (user,) = result['users'].values()
            assert list(result['users']) == [key] and result['client_peak_inflight'] == 1
            assert user['ids'] == case['generated_ids'] and len(user['ids']) == 64
            times = user['client_arrivals_s']; assert len(times)==64 and all(a<=b for a,b in zip(times,times[1:]))
            durations.append(times[63] - times[33]); first.append(user['ttft_s'])
            assert durations[-1] == case['late_seconds'] and first[-1] == case['ttft_s']
            sources.append(dict(case=key, round=i, raw_http_sha256=identity))
        tps=120 / sum(durations); ttft=median(first)
        assert tps==row['late_tok_s'] and ttft==row['median_ttft_s']
        rounds.append(dict(arm=row['arm'],late_tok_s=tps,median_ttft_s=ttft,mean_token_ms=1000/tps))
    pairs=report['matched_pairs']; assert len(pairs)==8 and all(p['same_ids'] and not p['changed_work'] for p in pairs)
    quality=report['quality']; assert quality['archived_heads_match'] and quality['archived_answers_match']
    assert quality['measured_quality_preserved'] and quality['exact_uncertain_heads']==quality['uncertain_heads']==10
    assert len(quality['heads'])==28 and all(v['fp32_exact'] and v['max_abs']==0 for v in quality['heads'].values())
    controls=[r for r in rounds if r['arm']=='stock']; changes=[r for r in rounds if r['arm']=='tuned']
    relative=[b['late_tok_s']/a['late_tok_s'] for a,b in zip(controls,changes,strict=True)]
    activity=report['projection_comparison']; assert len(activity)==4 and all(s['same_expert_work'] and s['same_output'] for s in activity)
    kernels=[s['arms']['tuned']['kernel_ms'] for s in activity]
    return dict(package_sha256=report['package_sha256'],report_sha256=sha256(report_path.read_bytes()).hexdigest(),rounds=rounds,raw_http=sources,
                paired_speedups=relative,pooled_control_tok_s=2/sum(1/r['late_tok_s'] for r in controls),
                pooled_candidate_tok_s=2/sum(1/r['late_tok_s'] for r in changes),control_projection_ms=[s['arms']['stock']['projection_ms'] for s in activity],
                candidate_projection_ms=[s['arms']['tuned']['projection_ms'] for s in activity],kernel_time_ms=kernels,
                mean_unchanged_serial_kernel_ceiling_tok_s=1000/(sum(kernels)/len(kernels)),
                scope='Sixteen independent raw HTTP receipts. All four prompt histories run twice per projection configuration. The four matched pairs of GPU markers cover two traffic extremes at positions 34 and 60. The kernel-duration ceiling assumes the measured serial launch schedule and excludes all copy and host time.')


if __name__=='__main__': print(json.dumps(verify(Path(sys.argv[1])),indent=2))
