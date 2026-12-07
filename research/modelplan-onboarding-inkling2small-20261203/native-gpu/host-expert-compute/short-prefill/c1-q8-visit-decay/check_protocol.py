"""Exercise the configured singleton path and raw HTTP verifier before hardware submission."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
from verify_result import verify


def digest(path):return sha256(path.read_bytes()).hexdigest()

def run():
    class Projection:
        def __init__(self,native,tuned):self.tuned=tuned
        def write(self,line):return json.loads(line)
    sys.modules['projection_control']=SimpleNamespace(ProjectionAdmission=Projection)
    sys.modules['serving_helpers']=SimpleNamespace(read=None,save=None)
    spec=importlib.util.spec_from_file_location('protocol_under_test',HERE/'focused_serving.py');study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)
    seen=0
    for decay in (False,True):
        for grouped in (False,True):
            client=study.DecayedAdmission(None,decay,segmented=grouped)
            assert client.tuned and client.segmented_uploads==grouped
            for request,eligible in [({'append':True,'tokens':[2],'max_tokens':1},True),({'append':False,'tokens':[2],'max_tokens':1},False),
                    ({'prefill_sessions':[[1,0,[2],True]]},False),({'append':True,'tokens':[2,3],'max_tokens':1},False),({'append':True,'tokens':[2],'max_tokens':2},False)]:
                assert client.write(json.dumps(request))==dict(request,**({'solo_visit_decay':True} if eligible and decay else {}));seen+=1
    prev=SHORT/'c1-q8-solo-projections'; report=json.loads((prev/'c1-trace.json').read_bytes());proof=json.loads((prev/'original-client-check.json').read_bytes())
    assert proof['archive_sha256']==digest(prev/'verified-client-records.tar.gz') and proof['report_sha256']==digest(prev/'c1-trace.json')
    reference=[x for x in report['activity']['steps'] if x['arm']=='tuned'];tuned=deepcopy(reference);stock=deepcopy(reference)
    for row in stock:row['arm']='stock'
    for row in tuned:row['counters']['expert_upload_bytes']-=11985408
    report['residency_comparison']=study.effects(dict(steps=stock+tuned));assert all(x['fewer_bytes']==11985408 for x in report['residency_comparison'])
    corrupt=deepcopy(tuned);corrupt[0]['output']=[0];
    try:study.effects(dict(steps=stock+corrupt))
    except AssertionError:pass
    else:raise AssertionError('changed output accepted')
    for rnd in report['rounds']:
        for case in rnd['cases']:case['ranked_visit_layers']=([0]*11+[48]*52 if rnd['arm']=='tuned' else [0]*63)
    report['control_setting']=dict(segmented=False,fixture=True)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        with tarfile.open(prev/'verified-client-records.tar.gz') as archive:
            assert len(archive.getmembers())==49 and all(x.isfile() for x in archive.getmembers());archive.extractall(root,filter='data')
        file=root/'c1-trace.json';file.write_text(json.dumps(report)); checked=verify(root); assert checked['paired_speedups']==proof['paired_speedups']
        report['rounds'][1]['cases'][0]['ranked_visit_layers']=[0]*63;file.write_text(json.dumps(report))
        try:verify(root)
        except AssertionError:pass
        else:raise AssertionError('inactive retention accepted')
    return dict(native_commit=(HERE/'native.commit').read_text().strip(),request_shapes=seen,archived_http_turn_files=16,
                checked_paired_markers=4,rejected_changed_output=True,rejected_inactive_retention=True,
                dry_run_only=True,assets={n:digest(HERE/n) for n in ('focused_serving.py','run.py','verify_result.py','native.patch')})

if __name__=='__main__':print(json.dumps(run(),indent=2))
