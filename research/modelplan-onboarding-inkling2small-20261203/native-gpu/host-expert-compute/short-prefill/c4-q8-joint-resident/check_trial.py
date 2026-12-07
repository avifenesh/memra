"""Check policy selection, request fields, and retained accounting on archived native records."""
import ast
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from select_control import select_control

HERE = Path(__file__).resolve().parent


def check():
    arms = ('joint', 'joint_shortlist', 'joint_shortlist_decay')
    verification = dict(report_sha256='test', quality={arm:{'measured_quality_preserved':True} for arm in arms},
                        paired_late_gain_percent={'joint-to-'+arms[1]:[3,4], 'joint-to-'+arms[2]:[5,6]})
    assert select_control(verification)['arm'] == arms[2]
    verification['paired_late_gain_percent']['joint-to-'+arms[2]][0] = -1
    assert select_control(verification)['arm'] == arms[1]
    verification['quality'][arms[1]]['measured_quality_preserved'] = False
    assert select_control(verification)['arm'] == arms[0]
    driver = HERE/'focused_serving.py'
    tree = ast.parse(driver.read_text())
    tree.body = [s for s in tree.body if getattr(s,'name','') in ('DecodeOptions','check_staging')]
    symbols = {'json':json}
    exec(compile(tree,str(driver),'exec'),symbols)
    log=[]
    options = SimpleNamespace(proc=None,stdin=SimpleNamespace(write=log.append))
    modes = {'grouped':'overlap_gather_grouped_retained','resident_first':'overlap_gather_grouped_resident_first'}
    for arm, mode in modes.items():
        for shortlist in (False,True):
            client = symbols['DecodeOptions'](options,arm,shortlist)
            for req in ({'prefill_sessions':[[0,0,[5],True]]},{'decode_sessions':[[0,7],[1,9],[2,12],[3,2]]}):
                client.write(json.dumps(req)); actual=json.loads(log[-1])
                expected = dict(req,joint_q8_attention=True,router_shortlist=shortlist,expert_wave_transfer=mode) if 'decode_sessions' in req else req
                assert actual==expected
    joint = json.loads((HERE.parent/'c4-q8-grouped-retained/c4-grouped-retained.json').read_bytes())
    counters = [s['counters'] for row in joint['trials']['joint']['rounds'] if row['arm']=='joint' for s in row['decode_profile'][-30:]]
    for n in counters:
        symbols['check_staging'](n,'grouped')
    precursor=json.loads((HERE.parent/'c4-q8-resident-first/c4-resident-first.json').read_bytes())
    candidate=[s['counters'] for row in precursor['trials']['resident_first']['rounds'] if row['arm']=='resident_first' for s in row['decode_profile'][-30:]]
    for n in candidate:
        symbols['check_staging'](dict(n,joint_q8_layers=48),'resident_first')
    assert sum(n['retained_only_split_bytes'] for n in candidate)>0
    return dict(checked_policy_selections=3,checked_requests=len(log),real_joint_grants=len(counters),
                precursor_split_grants=len(candidate), mean_joint_uploaded_GB=mean(n['expert_upload_bytes'] for n in counters)/1e9,
                scope='Control uses observed C4 joint data. Candidate checks the measured six-rule split counters with a synthetic joint-layer field. The new binary needs a fresh matched measurement.')


if __name__=='__main__':
    print(json.dumps(check(),indent=2))
