"""Reuse the authenticated solo projection harness with the measured grouped-upload control."""
import importlib.util
from hashlib import file_digest
import json
from pathlib import Path
import sys
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
PROJECTION='227e9a182778cf9ec3d334c69d8e524763f177333607204d3b500b6668cde22e'

def sha(path):
    with path.open('rb') as file:return file_digest(file,'sha256').hexdigest()

def counts(case):
    keys=('expert_upload_calls','expert_upload_bytes','expert_cache_hits','expert_cache_misses','router_host_round_trips')
    return [(step['position'],tuple(step['counts'][k] for k in keys)) for step in case['steps']]

def verify_uploads(measured, reference):
    assert measured['checkpoint']==reference['checkpoint'] and measured['cache']==reference['cache']=='q8'
    expected={c['case']:counts(c) for c in reference['rounds'][1]['cases']}
    assert reference['rounds'][1]['arm']=='segments' and len(expected)==4
    for rnd in measured['rounds']:
        assert {c['case'] for c in rnd['cases']}==expected.keys()
        for case in rnd['cases']:
            assert counts(case)==expected[case['case']]
    assert len(measured['rounds'])==4
    return sum(len(profile) for profile in expected.values())*4

def main(identity,out):
    p=ROOT/'engine'/('memra-mel-c1-q8-solo-projections-'+PROJECTION[:16]);assert sha(p/'files.json')==PROJECTION
    for name,digest in json.loads((p/'files.json').read_bytes()).items():assert sha(p/name)==digest
    spec=importlib.util.spec_from_file_location('projection_driver',p/'run.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    previous=base.overrides
    def overrides(common,solo,files,candidate,native):
        assets=previous(common,solo,files,p,True)
        assets['baseline_projections.py']=p/'focused_serving.py'
        assets['focused_serving.py']=HERE/'focused_serving.py'
        return assets
    base.overrides=overrides;base.HERE=HERE
    sys.path.insert(0,str(p));base.main(identity,out)
    measured=json.loads((out/'c1-trace.json').read_bytes());quality=json.loads((out/'http-verification.json').read_bytes())
    control=json.loads((HERE/'segmented-control.json').read_bytes());verified=json.loads((HERE/'segmented-proof.json').read_bytes())
    assert verified['report_sha256']==sha(HERE/'segmented-control.json') and verified['verified_original_turn_files']==16
    n=verify_uploads(measured,control)
    save(out,'cumulative',dict(phase='complete',package_sha256=identity,verified_upload_grants=n,segmented_control_sha256=verified['report_sha256'],**{k:v for k,v in quality.items() if k!='package_sha256'}))

def save(out,name,value):
    f=out/(name+'.pending');f.write_text(json.dumps(value,indent=2)+'\n');f.replace(out/(name+'.json'))

if __name__=='__main__':
    out=ROOT/'results'/HERE.name;out.mkdir(parents=True,exist_ok=True)
    try:main(sys.argv[1],out)
    except Exception:save(out,'c4-error',dict(package_sha256=sys.argv[1],error=traceback.format_exc()));raise
