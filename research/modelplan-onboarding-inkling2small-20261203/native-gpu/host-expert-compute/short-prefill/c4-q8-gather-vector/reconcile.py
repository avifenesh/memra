"""Collect the native build and run the matched CPU/CUDA trial on the sponsor."""
import fcntl
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-joint-shortlist'))
from collect_build import collect
sys.path.insert(0,str(SHORT/'c4-q8-scaling'))
from reconcile_scaling import BASE, module

def run():
    commit=(HERE/'native.commit').read_text().strip()
    collect(HERE, 'bench-runs/memra-inkling2-small/kv-precision/c4-q8-gather-vector',
            '/home/avifenesh/projects/inference/memra-inkling2-gather-vector',commit,'c12773eadced0b6f939e7f569f2a5190b70f3990',
            ('copies_borrowed_spans_across_worker_and_cache_line_boundaries',))
    collector=module('vector_lane_collector',BASE/'reconcile.py')
    control=HERE/'linux-control.json'
    if not control.is_file():return
    arms=json.loads(control.read_bytes());assert len(arms['wave_sha256'])==9 and arms['bytes_per_sweep']==291589632
    verified=dict((name,digest) for digest,name in (line.split() for line in (HERE/'bridge-sha256.txt').read_text().splitlines()))
    assert all(collector.sha(HERE/name)==value for name,value in verified.items())
    assets={n:HERE/n for n in ('run.py','fixture.json','gather_bench.py','gather-vector.so','native.commit')}
    assets['cpu-control.json']=control
    collector.reconcile_lane(HERE,assets,'vector-report','vector-error')

if __name__=='__main__':
    with (HERE/'reconcile.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit(0)
        run()
