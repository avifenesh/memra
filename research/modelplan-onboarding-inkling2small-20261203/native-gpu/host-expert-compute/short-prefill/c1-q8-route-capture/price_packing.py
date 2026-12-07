"""Calculate how much of a CPU gather must be reused or overlapped to repay pinned staging."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent


def read(path):return json.loads(path.read_bytes())


def price():
    folder=SHORT/'c4-q8-grouped-retained'
    source=folder/'c4-grouped-retained.json';report=read(source)
    receipt=read(folder/'c4-activity-verified.json')
    assert sha256(source.read_bytes()).hexdigest()==receipt['report_sha256']
    inputs=read(HERE/'host-transfers.json'); rates={}
    for arm in ('eight','grouped'):
        runs=[r for r in report['trials']['grouped']['rounds'] if r['arm']==arm];assert len(runs)==2
        rows=[step['counters'] for r in runs for step in r['decode_profile'][-30:]];assert len(rows)==60
        size=sum(c['pinned_retained_bytes'] for c in rows);elapsed=sum(c['pinned_retained_prepare_ns'] for c in rows)
        groups=sum(c['pinned_retained_packs'] for c in rows);fills=sum(c['pinned_retained_fills'] for c in rows)
        assert all(c['pinned_retained_bytes']>0 and c['pinned_retained_prepare_ns']>0 for c in rows)
        rates[arm]=dict(eligible_grants=len(rows),GB_s=size/elapsed,mean_experts_per_pack=fills/groups)
    estimates={}
    for label,group,arm in [('projections','projection_experiment','tuned'),('segmented','grouped_upload_experiment','segments')]:
        m=inputs[group]['mean'][arm];size=m['bytes']; credit=m['possible_copy_service_reduction_ms']
        assert m['pinned_bytes']==m['overlap_ms']==0
        sources={}
        for name,r in rates.items():
            prep=size/(r['GB_s']*1e6)
            sources[name]=dict(predicted_CPU_prepare_ms=prep,min_prep_ms_to_hide_or_avoid=max(0,prep-credit),
                               min_prep_fraction_to_hide_or_avoid=max(0,1-credit/prep))
        estimates[label]=dict(marked_grants=4,active_copy_credit_ms=credit,break_even_serial_pack_GB_s=size/(credit*1e6),borrowed_C4_preparation_rates=sources)
    return dict(checkpoint=report['checkpoint'],source_report_sha256=receipt['report_sha256'],measured_C4_prepare=rates,solo=estimates,
        scope='Byte-weighted native CPU prepare rates in 2 x 30 C4 grants per arm. Apply those rates to the four measured C1 payloads only as a sensitivity estimate. Single-user locality, grouping, worker utilization, CPU stalls and overlap require direct measurement. The break-even calculation credits transfer service only and holds submission gaps fixed.')

if __name__=='__main__':print(json.dumps(price(),indent=2))
