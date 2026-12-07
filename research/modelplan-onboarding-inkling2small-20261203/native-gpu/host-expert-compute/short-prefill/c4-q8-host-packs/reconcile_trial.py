"""Dispatch the host pack crossover once both native build and measured parent are ready."""
import fcntl
import gzip
import subprocess
import tempfile
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-scaling'))
from reconcile_scaling import BASE, module
sys.path.insert(0,str(SHORT/'c4-q8-joint-resident'))
from select_control import select_control


def read(path):
    return json.loads(path.read_bytes())


def collect_diag(collector, job, report):
    capture = report['route_capture']
    assert capture['package_sha256'] == job['package_sha256']
    for name in ('expert-routes.json.gz', 'dma-preflight.json'):
        path = HERE/name
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            source = path if path.is_file() else Path(directory)/name
            if source != path:
                subprocess.run(['instabox','pull','rtx6000',job['output']+'/'+name,str(source)],check=True,timeout=75)
            if name.endswith('.gz'):
                assert collector.sha(source) == capture['archive_sha256']
                records = json.loads(gzip.decompress(source.read_bytes()))
                assert len(records) == capture['grants'] == 63
                trials = [r for r in report['trials']['host_packs']['rounds'] if r['arm']=='host_packs']
                matches = [0]*len(trials)
                keys = ('expert_upload_bytes','gathered_upload_bytes','pinned_retained_bytes','retained_host_hit_bytes')
                for step,row in enumerate(records):
                    width = len(row['batch'])
                    positions = [[sid,pos] for (sid,_),pos in zip(row['batch'],row['starting_positions'],strict=True)]
                    assert width == len(row['tokens']) == 4 and len({sid for sid,_ in positions})==4
                    routes = row['expert_routes']
                    assert sorted(layer for layer,_ in routes)==list(range(48))
                    assert all(len(ids)==width*8 and all(type(i) is int and 0 <= i < 384 for i in ids) for _,ids in routes)
                    for arm,rnd in enumerate(trials):
                        ref = rnd['decode_profile'][step]
                        matches[arm] += positions==ref['positions'] and all(row['counters'].get(k,0)==ref['counters'].get(k,0) for k in keys)
                assert matches == capture['timed_matching_grants']
            else:
                result = read(source)
                assert result['package_sha256'] == job['package_sha256']
                assert all(result.get(k)==v for k,v in read(HERE/'dma-test-build.json').items())
                assert 'test result: ok. 1 passed; 0 failed' in result['output']
            if source != path:
                source.replace(path)


def main():
    parent = SHORT/'c4-q8-joint-shortlist'
    if not (HERE/'capture-build/cache-build.json').is_file():
        return
    if not (parent/'http-verification.json').exists() or not (HERE/'dma-test-build.json').exists():
        return
    collector = module('host_pack_collector', BASE/'reconcile.py')
    report = parent/'c4-joint-shortlist.json'
    verified = read(parent/'http-verification.json')
    assert verified['report_sha256']==collector.sha(report)
    validation=read(HERE/'protocol-check.json')
    assert validation['driver_sha256']==collector.sha(HERE/'focused_serving.py') and validation['checked_grants']==120
    assert validation['http_sha256']==collector.sha(HERE/'heldout_http.py') and validation['runner_sha256']==collector.sha(HERE/'run.py')
    selected = select_control(verified)
    assert read(report)['quality'][selected['arm']]['measured_quality_preserved']
    pack_build=read(HERE/'cache-build.json')
    capture_dir=HERE/'capture-build'
    build = read(capture_dir/'cache-build.json')
    lineage=[read(SHORT/name/'cache-build.json') for name in ('c4-q8-joint-resident','c1-q8-solo-projections')]
    assert read(report)['build']['native_commit']==lineage[0]['parent_commit']
    lineage.append(pack_build)
    assert all(a['native_commit']==b['parent_commit'] for a,b in zip(lineage,lineage[1:]))
    assert lineage[-1]['native_commit']==build['parent_commit']
    collector.save(HERE,'native-lineage',lineage)
    for directory,receipt in ((HERE,pack_build),(capture_dir,build)):
        assert all(collector.sha(directory/name)==digest for name,digest in receipt['digests'].items())
    assets = {name: HERE/name for name in ('run.py','focused_serving.py','native-lineage.json','dma-test-build.json','host-pack-tests.native')}
    for n in ('cache-build.json','visit-retention.native'): assets[n]=capture_dir/n
    assets['select_control.py']=SHORT/'c4-q8-joint-resident/select_control.py'
    assets.update({'pinned-result.json':SHORT/'c4-q8-pinned-retained/c4-transfer.json','joint-parent.json':report,
                   'joint-parent-http.json':parent/'http-verification.json','heldout_http.py':HERE/'heldout_http.py',
                   'eight-projections.json':SHORT/'c4-q8-residual-projections/c4-cold-router.json'})
    collector.reconcile_lane(HERE, assets, 'c4-host-packs', 'c4-error')
    verified_path = HERE/'grouped-host_packs-verified.json'
    if not verified_path.is_file():
        sys.path.insert(0,str(SHORT/'c4-q8-grouped-retained'))
        from collect_pairs import main as collect_http
        collect_http(HERE,'c4-host-packs.json')
    result = HERE/'c4-host-packs.json'
    if result.is_file() and read(result).get('phase')=='complete':
        collect_diag(collector, read(HERE/'job.json'), read(result))
        from physical_routes import analyze
        collector.save(HERE,'route-physical-limits',analyze(read(result),HERE/'expert-routes.json.gz'))


if __name__=='__main__':
    with (HERE/'trial.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
