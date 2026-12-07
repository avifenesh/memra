"""Verify request composition and rejection of a single miscounted H2D grant."""
import ast
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from run import verify_uploads
HERE=Path(__file__).resolve().parent
SHORT=HERE.parent

def definition(path,name,env):
    tree=ast.parse(path.read_text());tree.body=[s for s in tree.body if getattr(s,'name',None)==name];assert len(tree.body)==1
    exec(compile(tree,str(path),'exec'),env);return env[name]

base=definition(SHORT/'kv-c4-k8v5/visit_serving.py','Admission',{'json':json});parent=definition(SHORT/'c1-q8-solo-projections/focused_serving.py','ProjectionAdmission',{'json':json,'Admission':base});klass=definition(HERE/'focused_serving.py','SegmentedProjections',{'parent':SimpleNamespace(ProjectionAdmission=parent)})
writes=[];cli=SimpleNamespace(proc=SimpleNamespace(pid=10,stdout=None),stdin=SimpleNamespace(write=writes.append))
for tuned in (False,True):
    client=klass(cli,tuned)
    for req,expected in [({'append':True,'tokens':[4],'session':0,'max_tokens':1},tuned),({'append':False,'tokens':[4,5],'session':0,'max_tokens':1},False)]:
        client.write(json.dumps(req));actual=json.loads(writes[-1]);assert actual['router_shortlist'] and actual['solo_bf16_projections']==expected
        if req['append']:assert actual['segmented_uploads'] is True
r=json.loads((SHORT/'c1-q8-combined/c1-trace.json').read_bytes());trial=dict(r,rounds=[deepcopy(r['rounds'][1]) for _ in range(4)]);n=verify_uploads(trial,r);assert n==1008
trial['rounds'][0]['cases'][0]['steps'][0]['counts']['expert_upload_calls']+=1
try:verify_uploads(trial,r)
except AssertionError:pass
else:raise AssertionError('accepted a changed upload count')
print(json.dumps(dict(requests=len(writes),matched_grants=n,changed_grant_rejected=True,assets={n:sha256((HERE/n).read_bytes()).hexdigest() for n in ('focused_serving.py','run.py')}),indent=2))
