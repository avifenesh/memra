"""Dispatch the resident-first crossover once both native build and measured parent are ready."""
import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-scaling'))
from reconcile_scaling import BASE, module
from select_control import select_control


def read(path):
    return json.loads(path.read_bytes())


def main():
    parent = SHORT/'c4-q8-joint-shortlist'
    if not (parent/'http-verification.json').exists() or not (HERE/'cache-build.json').exists():
        return
    collector = module('joint_resident_collector', BASE/'reconcile.py')
    report = parent/'c4-joint-shortlist.json'
    verified = read(parent/'http-verification.json')
    assert verified['report_sha256']==collector.sha(report)
    selected = select_control(verified)
    assert read(report)['quality'][selected['arm']]['measured_quality_preserved']
    build = read(HERE/'cache-build.json')
    assert build['parent_commit']==read(report)['build']['native_commit']
    assert all(collector.sha(HERE/name)==digest for name,digest in build['digests'].items())
    assets = {name: HERE/name for name in ('run.py','focused_serving.py','select_control.py','cache-build.json','visit-retention.native')}
    assets.update({'pinned-result.json':SHORT/'c4-q8-pinned-retained/c4-transfer.json','joint-parent.json':report,
                   'joint-parent-http.json':parent/'http-verification.json','heldout_http.py':SHORT/'c4-q8-grouped-retained/heldout_http.py',
                   'eight-projections.json':SHORT/'c4-q8-residual-projections/c4-cold-router.json'})
    collector.reconcile_lane(HERE, assets, 'c4-joint-resident', 'c4-error')
    verified_path = HERE/'grouped-resident_first-verified.json'
    if not verified_path.is_file():
        sys.path.insert(0,str(SHORT/'c4-q8-grouped-retained'))
        from collect_pairs import main as collect_http
        collect_http(HERE,'c4-joint-resident.json')


if __name__=='__main__':
    with (HERE/'trial.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
