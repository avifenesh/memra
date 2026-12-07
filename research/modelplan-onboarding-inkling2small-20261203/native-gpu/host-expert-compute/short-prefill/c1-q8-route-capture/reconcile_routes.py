"""Collect the offline native build, run the diagnostic and check original route archives."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-scaling'))
from reconcile_scaling import BASE,module
sys.path.insert(0,str(SHORT/'c4-q8-joint-shortlist'))
from collect_build import collect
from price_routes import analyze


def run():
    protocol=json.loads((HERE/'protocol-check.json').read_bytes())
    assert all(sha256((HERE/name).read_bytes()).hexdigest()==digest for name,digest in protocol['source_sha256'].items())
    commit=(HERE/'native.commit').read_text().strip()
    parent=(SHORT/'c4-q8-early-gate/native.commit').read_text().strip()
    collect(HERE,'bench-runs/memra-inkling2-small/kv-precision/c1-q8-route-capture',
            '/home/avifenesh/projects/inference/memra-inkling2-solo-route-capture',commit,parent,
            ('scattered_host_spans_preserve_all_expert_fields_and_bits',))
    if not (HERE/'cache-build.json').exists():
        state=subprocess.check_output(['ssh','linux','systemctl','--user','show','memra-inkling-solo-route-build','--property=ActiveState','--value'],text=True,timeout=15).strip()
        if state=='failed':raise RuntimeError('Offline solo route capture build failed on Linux')
        return
    assert 'solo_route_capture_requires_one_decode_grant ... ok' in (HERE/'protocol-tests.log').read_text()
    reference=SHORT/'c1-q8-solo-projections/c1-trace.json'
    original=json.loads((reference.parent/'original-client-check.json').read_bytes())
    assert sha256(reference.read_bytes()).hexdigest()==original['report_sha256']
    assets={n:HERE/n for n in ('run.py','focused_serving.py','visit-retention.native','cache-build.json')}
    assets['measured-solo.json']=reference
    collector=module('solo_route_collector',BASE/'reconcile.py')
    collector.reconcile_lane(HERE,assets,'solo-routes','c4-error')
    job=json.loads((HERE/'job.json').read_bytes())
    if not (HERE/'composition.json').exists():
        folder=Path(job['output']).parent.parent/'engine'/Path(job['output']).name
        verify=['instabox','exec','--timeout','45','rtx6000','--','/opt/venv/bin/python','-c',
                (HERE/'check_deployed.py').read_text(),str(folder),job['package_sha256']]
        checked=json.loads(subprocess.check_output(verify,text=True,timeout=65))
        assert checked['package_sha256']==job['package_sha256'] and checked['requests_checked']==4
        collector.save(HERE,'composition',checked)
    report=HERE/'solo-routes.json'
    if not report.exists() or json.loads(report.read_bytes())['phase']!='complete' or (HERE/'route-bounds.json').exists():return
    cases=json.loads(report.read_bytes())['cases']
    assert set(cases)=={r['case'] for r in json.loads(reference.read_bytes())['rounds'][1]['cases']}
    for name,case in cases.items():
        file=HERE/(name+'-expert-routes.json.gz')
        if not file.exists():
            with tempfile.TemporaryDirectory(dir=HERE) as d:
                pending=Path(d)/file.name
                subprocess.run(['instabox','pull','rtx6000',job['output']+'/'+file.name,str(pending)],check=True,timeout=110)
                assert sha256(pending.read_bytes()).hexdigest()==case['archive_sha256']
                pending.replace(file)
        assert sha256(file.read_bytes()).hexdigest()==case['archive_sha256']
    collector.save(HERE,'route-bounds',analyze())

if __name__=='__main__':
    with (HERE/'reconcile.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        run()
