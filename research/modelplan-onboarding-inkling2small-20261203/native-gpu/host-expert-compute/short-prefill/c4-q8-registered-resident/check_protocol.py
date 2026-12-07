"""Exercise both wire modes and reject counterexamples to the matched-work test."""
import ast
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import Mock

HERE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check():
    driver = HERE/'focused_serving.py'
    tree = ast.parse(driver.read_text()); tree.body = [node for node in tree.body if not isinstance(node,(ast.Import,ast.ImportFrom))]
    ns = dict(json=json,mean=mean);exec(compile(tree,str(driver),'exec'),ns)
    log = Mock(); sink = SimpleNamespace(proc=None,stdin=log)
    for arm,mode in ns['TRANSFERS'].items():
        for request in ({'decode_sessions':[[1,42],[2,46],[3,10],[0,19]]}, {'prefill_sessions':[[0,0,[42],True]]}, {'reset_session':True}):
            ns['DecodeOptions'](sink,arm,True).write(json.dumps(request))
            got = json.loads(log.write.call_args.args[0]); expected=dict(request)
            if 'decode_sessions' in request: expected.update(expert_wave_transfer=mode,router_shortlist=True,joint_q8_attention=True)
            assert got==expected
    control = json.loads((HERE.parent/'c4-q8-joint-resident/c4-joint-resident.json').read_bytes())
    rows = [r for r in control['trials']['resident_first']['rounds'] if r['arm']=='resident_first']
    rejected=0
    for row in rows:
        for step in row['decode_profile'][-30:]:
            n=step['counters'];ns['check_staging'](n,'resident_first')
            sample=dict(n, registered_direct_bytes=n['gathered_upload_bytes']//2, registered_copy_ranges=n['gathered_upload_waves']+10, registered_copy_submissions=n['gathered_upload_waves']+10)
            ns['check_staging'](sample,'registered')
            for change in ({'registered_direct_bytes':n['gathered_upload_bytes']+1}, {'registered_copy_ranges':0}, {'registered_copy_submissions':0,'registered_copy_ranges':0}):
                try: ns['check_staging'](dict(sample,**change),'registered')
                except AssertionError: rejected+=1
                else: raise AssertionError(change)
    assert len(rows)==2 and rejected==180
    # The Layby bridge retains the fields validated above on timed HTTP grants.
    cols={s.value for s in ast.walk(ast.parse((HERE/'heldout_http.py').read_text())) if isinstance(s,ast.Constant) and isinstance(s.value,str)}
    assert set(ns['WORK']) | {'registered_direct_bytes','registered_copy_ranges','registered_copy_submissions','registered_locked_bytes','registered_setup_ns'} <= cols
    return dict(checked_requests=log.write.call_count,previous_control_grants=60,synthetic_registered_grants=60,rejected_counterexamples=rejected,
                sha256={name:digest(HERE/name) for name in ('focused_serving.py','heldout_http.py','run.py','registration-map.json')})


if __name__=='__main__': print(json.dumps(check(),indent=2))
