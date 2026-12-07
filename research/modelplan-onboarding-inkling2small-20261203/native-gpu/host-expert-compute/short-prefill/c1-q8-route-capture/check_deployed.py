"""Exercise the deployed request composition on the sponsor without reserving the GPU."""
from hashlib import file_digest
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace


def sha(path):
    with path.open('rb') as stream:return file_digest(stream,'sha256').hexdigest()


class Checked(Exception):pass


def check(folder,package):
    spec=importlib.util.spec_from_file_location('capture_package',folder/'run.py')
    package_driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(package_driver)
    real_module=package_driver.module
    receipt={}
    def module(name,path):
        if name!='visit_trial':return real_module(name,path)
        runtime=path.parent
        focus=real_module('capture_service',runtime/'focused_serving.py')
        class LoadBoundary(Exception):pass
        def inspect_layout(*args):
            raise LoadBoundary
        focus.layout=inspect_layout
        measured=json.loads((runtime/'measured-solo.json').read_bytes())
        common=dict(gpu=measured['gpu'],checkpoint=measured['checkpoint'],package_sha256=package)
        members=[{'case':c['case']} for c in measured['rounds'][1]['cases']]
        with tempfile.TemporaryDirectory() as test:
            root=Path(test)
            try:focus.run(runtime,root,common,None,None,None,None,None,None,None,None,members)
            except LoadBoundary:pass
            else:raise AssertionError('dry capture did not reach its model loader')
            plan=json.loads((root/'solo-routes.json').read_bytes())
            assert plan['phase']=='loading' and plan['policy_sha256']==sha(runtime/'expert-policy.json')
            receipt.update(checked_capture_initialization=True,policy_sha256=plan['policy_sha256'])
        output=StringIO();wire=SimpleNamespace(stdin=output,proc=SimpleNamespace(stdout=None,pid=1))
        client=focus.CaptureAdmission(wire,True)
        shapes=[({'append':True,'tokens':[12],'session':1,'max_tokens':1},True),
                ({'append':False,'tokens':[12],'session':1,'max_tokens':1},False),
                ({'prefill_sessions':[[1,0,[12,34],True]]},False),({'memory_state':True},False)]
        for request,active in shapes:
            client.stdin.write(json.dumps(request)); data=json.loads(output.getvalue().splitlines()[-1]);
            assert data.get('capture_expert_routes',False)==active
            assert data['solo_bf16_projections']==active and data['router_shortlist'] and 'decode_sessions' not in data
            assert all(data[k]==v for k,v in request.items())
        result=json.loads((runtime/'cache-build.json').read_bytes())
        assert sha(runtime/'visit-retention.native')==result['binary_sha256']==sha(folder/'visit-retention.native')
        assert sha(runtime/'focused_serving.py')==sha(folder/'focused_serving.py')
        receipt.update(package_sha256=package,composed_manifest_sha256=sha(runtime/'files.json'),
                       native_sha256=result['binary_sha256'],requests_checked=len(shapes))
        raise Checked
    package_driver.module=module
    with tempfile.TemporaryDirectory() as dest:
        try:package_driver.main(package,Path(dest))
        except Checked:pass
    assert receipt
    return receipt

if __name__=='__main__':print(json.dumps(check(Path(sys.argv[1]),sys.argv[2]),indent=2))
