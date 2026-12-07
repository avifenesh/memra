"""Apply measured standalone projection gains to the qualified grouped-upload C1 setup."""
import fcntl
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-scaling'))
from reconcile_scaling import BASE,module

def read(file):return json.loads(file.read_bytes())

def run():
    collector=module('cumulative_c1',BASE/'reconcile.py')
    paths=[SHORT/name for name in ('c1-q8-combined','c1-q8-solo-projections')]
    if not all((p/'http-verification.json').is_file() for p in paths):return
    receipts=[]
    for p in paths:
        proof=read(p/'http-verification.json');report=p/'c1-trace.json'
        assert proof['report_sha256']==collector.sha(report)
        assert len(proof['paired_speedups'])==2
        receipts.append(proof)
    segmented,projection=receipts
    assert segmented['quality']['exact_heads']==28 and segmented['verified_original_turn_files']==16 and min(segmented['paired_speedups'])>1
    assert read(paths[1]/'c1-trace.json')['quality']['measured_quality_preserved']
    if min(projection['paired_speedups'])<=1 and not (HERE/'job.json').exists():
        collector.save(HERE,'projection-decision',dict(qualified=False,projection_report_sha256=projection['report_sha256'],paired=projection['paired_speedups'],reason='Independent solo projection gain did not reproduce in both orders. Keep the qualified segmented upload control.'))
        return
    check=read(HERE/'protocol-check.json');assert check['matched_grants']==1008 and all(collector.sha(HERE/n)==v for n,v in check['assets'].items())
    assets={n:HERE/n for n in ('run.py','focused_serving.py')}
    assets.update({'segmented-control.json':paths[0]/'c1-trace.json','segmented-proof.json':paths[0]/'http-verification.json'})
    collector.reconcile_lane(HERE,assets,'cumulative','c4-error')

if __name__=='__main__':
    with (HERE/'reconcile.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit(0)
        run()
