"""Exercise late worker discovery across creation of the real four-thread native pool."""
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from gather_bench import Span,team
from late_cpu import LateCPU

HERE=Path(__file__).resolve().parent
sys.path.insert(0,sys.argv[1])
from placement_trial import snapshot

def exercise(with_pool):
    assert snapshot(os.getpid())=={}
    # The original observer stores this pre-upload inventory at construction.
    observer=LateCPU(os.getpid(),{},users=4,prefix=2,output=4)
    with ExitStack() as stack:
        gather=None
        src=ct.create_string_buffer(bytes(range(256))*(1<<14));dst=ct.create_string_buffer(len(src));spans=(Span*1)(Span(ct.addressof(src),len(src)))
        class Native:
            def step_prompts(self,spans):return {}
            def joint_step(self,rows):
                nonlocal gather
                if with_pool and gather is None:
                    cpus=','.join(str(i) for i in sorted(os.sched_getaffinity(0))[:4]);_,gather=team(stack,HERE/'gather-vector.so',cpus)
                if gather:
                    for _ in range(128):assert gather(spans,ct.addressof(dst),len(src),False)
                return {}
        wrapped=observer.scheduler(SimpleNamespace(PrefillNative=Native,reset=None)).PrefillNative()
        wrapped.step_prompts([(i,0,[123],True) for i in range(4)])
        for pos in (1,2,3):wrapped.joint_step([(i,[34],pos,True) for i in range(4)])
        r=observer.result(2);assert r['complete'] and r['gather_worker_count']==(4 if with_pool else 0)
        if with_pool:assert r['gather_worker_cores']>0 and len(r['task_deltas'])==5 and dst.raw==src.raw
        else:assert r['gather_worker_cores'] is None and len(r['task_deltas'])==1
    return r

if __name__=='__main__':
    rows={key:exercise(value) for key,value in [('missing_team',False),('created_after_load',True)]}
    print(json.dumps(dict(observer_sha256=hashlib.sha256((HERE/'late_cpu.py').read_bytes()).hexdigest(),cases=rows),indent=2))
