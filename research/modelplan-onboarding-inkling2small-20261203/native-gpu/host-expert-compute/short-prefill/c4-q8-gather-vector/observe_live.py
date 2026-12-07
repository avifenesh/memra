"""Attribute CPU time to the gather workers of a verified running native binary."""
import json
import os
from pathlib import Path
import sys
import time

PROC=Path('/proc')

def process():
    candidates=[]
    for p in PROC.iterdir():
        if not p.name.isdigit():continue
        try:
            exe=os.readlink(p/'exe')
            if Path(exe).name in ('visit-retention.native','inkling2-exl3','visit-retention'):
                candidates.append((p,exe))
        except OSError:pass
    return candidates

def fields(p):
    raw=(p/'stat').read_text().rsplit(')',1)[1].split();sched=list(map(int,(p/'schedstat').read_text().split())) if (p/'schedstat').exists() else None
    return dict(ticks=int(raw[11])+int(raw[12]),start=int(raw[19]),minor=int(raw[7]),major=int(raw[9]),cpu=int(raw[36]),sched=sched)

def sample(p,report):
    workers={}
    for path in (p/'task').iterdir():
        try:
            if (path/'comm').read_text().strip()=='memra-wave-copy':
                workers[path.name]=dict(mask=sorted(os.sched_getaffinity(int(path.name))),**fields(path))
        except (OSError,ProcessLookupError):pass
    status=json.loads(report.read_bytes()) if report.is_file() else {}
    return dict(monotonic_ns=time.monotonic_ns(),process=fields(p),workers=workers,phase=status.get('phase'),rounds=len(status.get('rounds',[])))

def main():
    identity=sys.argv[1];report=Path(sys.argv[2])
    if not report.is_file() or json.loads(report.read_bytes()).get('phase')=='complete':
        print(json.dumps(dict(phase='waiting_for_matching_native')));return
    from hashlib import file_digest
    matches=[]
    for p,exe in process():
        try:
            with (p/'exe').open('rb') as handle:
                if file_digest(handle,'sha256').hexdigest()==identity:matches.append(p)
        except FileNotFoundError:pass
    if not matches:
        print(json.dumps(dict(phase='waiting_for_matching_native')));return
    p,=matches
    rows=[]
    for i in range(7):
        if i:time.sleep(1)
        rows.append(sample(p,report))
    assert len({r['process']['start'] for r in rows})==1
    print(json.dumps(dict(pid=int(p.name),native_sha256=identity,tick_hz=os.sysconf('SC_CLK_TCK'),samples=rows,scope='Passive one-second samples over a live job. Phase comes from the last flushed trial receipt and can lag the native operation. These are not the matched HTTP timing windows.')))

if __name__=='__main__':main()
