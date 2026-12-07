"""Verify the release, submit the serial RTX crossover and collect original Layby timestamps."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-joint-shortlist'))
from collect_build import collect,sha
sys.path.insert(0,str(SHORT/'c4-q8-scaling'))
from reconcile_scaling import BASE,module


def read(path):return json.loads(path.read_bytes())


def main():
    parent=SHORT/'c4-q8-joint-resident'; work='/home/avifenesh/projects/inference/memra-inkling2-registered-resident'
    revision=(HERE/'native.commit').read_text().strip(); ancestor=(parent/'native.commit').read_text().strip()
    collect(HERE,'bench-runs/memra-inkling2-small/kv-precision/c4-q8-registered-resident',work,revision,ancestor,
            ('registered_temporary_waves_keep_resident_first_and_grouped_fills',))
    if not (HERE/'cache-build.json').is_file():
        unit=subprocess.check_output(['ssh','linux','systemctl','--user','show','memra-inkling-c4-registered-resident-build','-p','ActiveState','--value'],text=True,timeout=15).strip()
        if unit=='failed':raise RuntimeError('The offline build failed. Inspect the Linux build and test logs.')
        return
    build=read(HERE/'cache-build.json'); assert build['parent_commit']==ancestor and all(sha(HERE/k)==v for k,v in build['digests'].items())
    protocol=read(HERE/'protocol-check.json');assert all(sha(HERE/k)==v for k,v in protocol['sha256'].items())
    previous=parent/'c4-joint-resident.json'; result=read(previous); proof=read(parent/'grouped-resident_first-verified.json')
    assert proof['partial_report_sha256']==sha(previous) and proof['measured_quality_preserved'] and min(proof['paired_late_gain_percent'])>0
    assert result['build']['native_commit']==ancestor and result['phase']=='complete'
    crossover=module('registered_resident_collector',BASE/'reconcile.py')
    first=next(r for r in result['trials']['resident_first']['rounds'] if r['arm']=='resident_first')
    crossover.save(HERE,'resident-policy',dict(checkpoint=result['checkpoint'],gpu=result['gpu'],native_commit=ancestor,report_sha256=sha(previous),
                  proof_sha256=sha(parent/'grouped-resident_first-verified.json'),measured_quality_preserved=True,control_policy=result['control_policy'],
                  registration_gib=32,opening=first['decode_profile'][0]['positions']))
    assets={name:HERE/name for name in ('run.py','focused_serving.py','heldout_http.py','resident-policy.json','registration-map.json','cache-build.json','visit-retention.native')}
    assets.update({'pinned-result.json':SHORT/'c4-q8-pinned-retained/c4-transfer.json','eight-projections.json':SHORT/'c4-q8-residual-projections/c4-cold-router.json',
                   'late_cpu.py':SHORT/'c4-q8-gather-vector/late_cpu.py'})
    crossover.reconcile_lane(HERE,assets,'c4-registered-resident','c4-error')
    if not (HERE/'resident_first-registered-verified.json').is_file():
        sys.path.insert(0,str(SHORT/'c4-q8-grouped-retained'))
        from collect_pairs import main as collect_pairs
        collect_pairs(HERE,'c4-registered-resident.json')


if __name__=='__main__':
    with (HERE/'trial.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        main()
