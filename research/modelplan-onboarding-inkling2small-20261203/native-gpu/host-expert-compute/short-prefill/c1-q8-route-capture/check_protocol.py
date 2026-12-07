"""Validate opt-in solo requests and two independent cache-cost checks before submitting."""
import ast
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(HERE))
from price_routes import price
from check_frozen_routes import check
sys.path.insert(0,str(SHORT/'kv-c4-k8v5/cache-retention'))
from oracle import exhaustive,min_reads


def run():
    class Admission:
        def write(self,line):return json.loads(line)
    namespace=dict(json=json,ProjectionAdmission=Admission)
    file=HERE/'focused_serving.py'
    tree=ast.parse(file.read_text())
    source=ast.Module([node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='CaptureAdmission'],[])
    exec(compile(source,str(file),'exec'),namespace)
    client=namespace['CaptureAdmission']()
    for request,select in (({'append':True,'tokens':[1],'max_tokens':1},True),({'append':False,'tokens':[1],'max_tokens':1},False),
                           ({'append':True,'tokens':[1,2],'max_tokens':1},False),({'append':True,'tokens':[1],'max_tokens':2},False),
                           ({'memory_state':True},False),({'decode_sessions':[[0,1],[1,2]]},False)):
        assert client.write(json.dumps(request))==dict(request,**({'capture_expert_routes':True} if select else {}))
    replay=check()
    assert replay==json.loads((HERE/'frozen-replay.json').read_bytes())
    layout=json.loads((SHORT/'c4-q8-host-packs/weight-layout.json').read_bytes())
    archive=SHORT/'kv-c4-k8v5/cache-retention/c4-retention-routes.npz'
    with np.load(archive,allow_pickle=False) as data:
        rows=data['rows'][data['indexes'][0,-30:,0]];bytes_per_expert=data['host_bytes'];slots=data['slots'].tolist()
        steps=[dict(routes=[[l,ids.tolist()] for l,ids in enumerate(row)],counts=dict(expert_upload_bytes=sum(int(bytes_per_expert[l,ids].sum()) for l,ids in enumerate(row)))) for row in rows]
    fixture=price(steps,layout,slots,56.0)
    assert fixture['late_grants']==30 and 0<fixture['ideal_max_avoidable_fraction']<1
    assert price(steps,layout,[0]*48,56.0)['ideal_max_avoidable_fraction']==0
    tiny=[{1,3,5},{0,3},{1,2,3},{1,2,6},{0,2}]
    assert all(exhaustive(tiny,n,warm)==min_reads(tiny,n,warm) for n in range(4) for warm in (True,False))
    return dict(request_shapes=6,exhaustive_oracle_checks=8,authentic_offline_late_grants=30,
                frozen_matched_native_grants=replay['matched_grants'],total_frozen_native_grants=replay['total_grants'],
                source_sha256={name:sha256((HERE/name).read_bytes()).hexdigest() for name in ('focused_serving.py','run.py','price_routes.py','native.patch')})

if __name__=='__main__':print(json.dumps(run(),indent=2))
