"""Count the four-user epilogue calls and price one group of requests per role."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-cpu-shards'))
from expert_windows import events,merged,duration


def price(rows,kind):
    labels={'conv':('key','value','attention_output','expert_output'), 'heads':('query','relative','key','value')}
    selected=[r for r in rows if f'ink2g_{kind}_kernel' in r[-1]]
    assert len(selected)==48*4*4
    totals={role:[0,0] for role in labels[kind]}
    for offset in range(0,len(selected),16):
        layer=selected[offset:offset+16]
        groups=(layer[:8:2],layer[1:8:2],layer[8:12],layer[12:]) if kind=='conv' else [layer[i::4] for i in range(4)]
        for role,group in zip(labels[kind],groups,strict=True):
            assert len(group)==4 and len({r[2] for r in group})==1
            times=[r[1]-r[0] for r in group];totals[role][0]+=sum(times);totals[role][1]+=max(times)
    return {role:dict(original_calls=192,grouped_calls=48,measured_ms=total/1e6,ideal_group_ms=best/1e6) for role,(total,best) in totals.items()}


def analyze():
    folder=SHORT/'c4-q8-joint-shortlist';path=folder/'c4-joint-shortlist.json';raw=(folder/'c4-timed-windows.tsv.gz').read_bytes();proof=json.loads((folder/'c4-timed-windows-source.json').read_bytes())
    assert sha256(raw).hexdigest()==proof['archive_sha256'];t=gzip.decompress(raw);assert sha256(t).hexdigest()==proof['extracted'];timeline=events(t)
    report=json.loads(path.read_bytes());result=[]
    for w in report['activity']['steps']:
        if w['arm']!='joint_shortlist_decay':continue
        rows=[e for e in timeline if w['start_ns']<=e[0] and e[1]<=w['end_ns']]
        groups={name:price(rows,name) for name in ('conv','heads')}
        observed=sum(role['measured_ms'] for r in groups.values() for role in r.values());ideal=sum(role['ideal_group_ms'] for r in groups.values() for role in r.values())
        check=sum(k['milliseconds'] for k in w['kernels_by_time'] if 'ink2g_conv_kernel' in k['kernel'] or 'ink2g_heads_kernel' in k['kernel']);assert abs(check-observed)<1e-6
        result.append(dict(position=w['position'],groups=groups,measured_ms=observed,ideal_four_user_ms=ideal,modeled_saved_ms=observed-ideal,actual_gpu_kernel_ms=w['kernel_ms']))
    assert len(result)==2
    return dict(checkpoint=report['checkpoint'],report_sha256=sha256(path.read_bytes()).hexdigest(),trace_sha256=proof['extracted'],windows=result,expected_calls_per_step={'control':1536,'grouped':384},scope='Two matched short C4 decode steps of the qualified winner. The modeled group takes as long as its longest independent user. Real grouped duration, launch submission cost and overlap remain to be timed.')

if __name__=='__main__':print(json.dumps(analyze(),indent=2))
