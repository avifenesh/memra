"""Sample the live serving process only when its executable matches the queued trial."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
SHORT=HERE.parent

def main():
    for name,receipt,build in [('c4-q8-host-packs','c4-host-packs','capture-build/cache-build.json'),('c1-q8-solo-projections','c1-trace','cache-build.json')]:
        parent=SHORT/name;job=json.loads((parent/'job.json').read_bytes());target=HERE/(name+'-worker-sample.json')
        if target.exists():continue
        report=job['output']+'/'+receipt+'.json'; binary=json.loads((parent/build).read_bytes())['binary_sha256']
        result=subprocess.run(['instabox','exec','--timeout','20','rtx6000','--','python3','-c',(HERE/'observe_live.py').read_text(),binary,report],capture_output=True,text=True,timeout=38)
        if result.returncode:raise RuntimeError(result.stderr[-650:])
        record=json.loads(result.stdout)
        if record.get('phase')=='waiting_for_matching_native':continue
        assert record['native_sha256']==binary and len(record['samples'])==7
        if not any(r['workers'] for r in record['samples']):continue
        record.update(job=job['job'],package_sha256=job['package_sha256']);tmp=target.with_suffix('.pending');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(target)

if __name__=='__main__':
    with (HERE/'observer.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit(0)
        main()
