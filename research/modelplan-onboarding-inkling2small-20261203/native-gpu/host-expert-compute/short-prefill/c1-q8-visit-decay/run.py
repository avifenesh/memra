"""Run the singleton cache-admission crossover in the authenticated solo projection runtime."""
import importlib.util
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

HERE=Path(__file__).resolve().parent
ENGINE=HERE.parent
PROJECTIONS='227e9a182778cf9ec3d334c69d8e524763f177333607204d3b500b6668cde22e'


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main(package,out):
    projected=ENGINE/('memra-mel-c1-q8-solo-projections-'+PROJECTIONS[:16])
    assert sha(projected/'files.json')==PROJECTIONS
    for name,digest in json.loads((projected/'files.json').read_bytes()).items():
        assert sha(projected/name)==digest
    solo=module('qualified_projection_driver',projected/'run.py')
    base=ENGINE/('memra-mel-kv-c4-k8v5-'+solo.BASE[:16])
    prior=ENGINE/('memra-mel-c1-q8-segmented-'+solo.SOLO[:16])
    assert sha(base/'run.py')=='7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9'
    driver=module('base_decoder',base/'run.py')
    driver.verify(base,solo.BASE)
    prior_files=driver.verify(prior,solo.SOLO)
    own=driver.verify(HERE,package)
    control=ENGINE/('memra-mel-serving-77-'+driver.CONTROL[:16]);driver.verify(control,driver.CONTROL)
    composition=json.loads((control/'comparison.json').read_bytes())
    sources=solo.overrides(base,prior,prior_files,projected,True)
    sources['projection_control.py']=projected/'focused_serving.py'
    sources.update({name:HERE/name for name in own if name!='run.py'})
    composition['overrides'].update({name:name for name in sources})
    with tempfile.TemporaryDirectory(prefix='solo-decay-',dir=ENGINE) as tmp:
        overlay=Path(tmp)/'overlay'; overlay.mkdir()
        runtime=Path(tmp)/'runtime'; runtime.mkdir()
        for name in set(composition['overrides'].values()):
            os.link(sources.get(name,control/name),overlay/name)
        compose=module('runtime_composer',control/'run.py').compose
        identity=compose(ENGINE/composition['parent_directory'],overlay,runtime,composition)
        sys.path[:0]=[str(runtime),str(ENGINE/'layby-python-aiohttp-3.12.15'),str(ENGINE/'mel-runtime-py313/deps')]
        module('visit_trial',runtime/'run.py').main(identity,out,backed_package=package)
    proof=module('solo_decay_receipt',HERE/'verify_result.py').verify(out)
    assert proof['package_sha256']==package
    pending=out/'visit-decay.pending'
    pending.write_text(json.dumps(dict(phase='complete',**proof),indent=2)+'\n')
    pending.replace(out/'visit-decay.json')


if __name__=='__main__':
    out=ENGINE.parent/'results'/HERE.name
    out.mkdir(parents=True,exist_ok=True)
    try:
        main(sys.argv[1],out)
    except Exception:
        pending=out/'c4-error.pending'
        pending.write_text(json.dumps(dict(package_sha256=sys.argv[1],error=traceback.format_exc()))+'\n')
        pending.replace(out/'c4-error.json')
        raise
