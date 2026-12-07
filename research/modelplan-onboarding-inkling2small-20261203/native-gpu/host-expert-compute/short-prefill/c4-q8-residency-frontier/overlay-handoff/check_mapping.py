"""Measure clean read-only overlay residency through verification, discard and remap."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import tempfile


def sample(path):
    info = {s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemAvailable:', 'MemFree:','Cached:','Shmem:'))}
    status = {s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/self/status').read_text().splitlines() if s.startswith(('VmRSS:','RssFile:','RssAnon:','RssShmem:'))}
    return {**info,**status}


def check(root):
    rows=[];size=64<<20
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        p=Path(tmp)/'overlay-sample';chunk=os.urandom(1<<20)
        with p.open('wb') as f:
            for _ in range(size//len(chunk)):f.write(chunk)
            f.flush();os.fsync(f.fileno())
        del chunk
        with p.open('rb',buffering=0) as f:
            offsets=[17,2<<20,size-1]
            data=[os.pread(f.fileno(),1,i)[0] for i in offsets]
            for attempt in range(3):
                with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
                    before=sample(p); digest=hashlib.sha256(m).hexdigest();scanned=sample(p)
                    m.madvise(mmap.MADV_DONTNEED); discarded=sample(p)
                    os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED);advised=sample(p)
                    assert [m[i] for i in offsets]==data
                detached=sample(p)
                with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as new:
                    reopened=sample(p);assert hashlib.sha256(new).hexdigest()==digest
                rows.append(dict(attempt=attempt,sha256=digest,before=before,scanned=scanned,discarded=discarded,advised=advised,detached=detached,reopened=reopened))
    return dict(file_bytes=size,device=os.stat(root).st_dev,rows=rows,dropped_rss_bytes=[r['scanned']['VmRSS']-r['discarded']['VmRSS'] for r in rows],unmapped_rss_bytes=[r['scanned']['VmRSS']-r['detached']['VmRSS'] for r in rows],discard_gain_guest_available_bytes=[r['discarded']['MemAvailable']-r['scanned']['MemAvailable'] for r in rows],detach_gain_guest_available_bytes=[r['detached']['MemAvailable']-r['scanned']['MemAvailable'] for r in rows])


if __name__=='__main__':
    import sys
    print(json.dumps(check(sys.argv[1]),indent=2))
