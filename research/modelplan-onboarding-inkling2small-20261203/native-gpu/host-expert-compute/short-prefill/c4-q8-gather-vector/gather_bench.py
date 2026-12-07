"""Compare the same native four-worker gather on matched, authenticated decode waves."""
import ctypes as ct
from contextlib import ExitStack
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import resource
from statistics import median
import time

PTR = ct.c_void_p
class Span(ct.Structure):
    _fields_ = [('start',PTR),('bytes',ct.c_size_t)]

def bind(lib, name, args, result):
    f=getattr(lib,name);f.argtypes=args;f.restype=result
    return f

def team(stack, lib_path, cpus):
    lib=ct.CDLL(str(lib_path))
    make=bind(lib,'make_team',[ct.c_char_p],PTR)
    drop=bind(lib,'drop_team',[PTR],None)
    wide=bind(lib,'has_wide_stores',[],ct.c_bool)()
    gather=bind(lib,'gather',[PTR,ct.POINTER(Span),ct.c_size_t,PTR,ct.c_size_t,ct.c_bool],ct.c_bool)
    pool=make(cpus.encode());assert pool
    stack.callback(drop,pool)
    return wide,lambda spans,out,size,use_wide: gather(pool,spans,len(spans),out,size,use_wide)

def guard(lib_path,cpus):
    with ExitStack() as stack:
        wide,gather=team(stack,lib_path,cpus)
        original=bytes((53*i+i//193)%256 for i in range(174751));src=ct.create_string_buffer(original)
        offsets=[(171,7),(47,8219),(8,0),(20001,60007),(10000,4095),(26711,4096),(123457,36513)]
        spans=(Span*len(offsets))(*(Span(ct.addressof(src)+off,n) for off,n in offsets))
        expected=b''.join(original[pos:pos+n] for pos,n in offsets)
        cases=0
        for mode in (False,True):
            for displacement in (0,1,15,31,32,63,64):
                dest=ct.create_string_buffer(len(expected)+130);base=ct.addressof(dest);ct.memset(base,165,len(dest));at=1+displacement
                ok=gather(spans,base+at,len(expected),mode)
                assert bool(ok)==(not mode or wide)
                payload=expected if ok else bytes([165])*len(expected)
                assert dest.raw==bytes([165])*at+payload+bytes([165])*(len(dest)-at-len(expected));cases+=1
                assert not gather(spans,base+at,len(expected)-1,mode)
        return dict(avx512f=wide,exact_guard_cases=cases,short_buffer_rejections=cases,worker_affinity=cpus or 'inherited')

def sources(stack,manifest,root,packed):
    # Preserve the original model offsets including page, cache-line and source alignment.
    limits={};descriptors={};seen=set();banks={};rows=[]
    for row in manifest['samples']:
        hi=max(x['logical_offset']+x['bytes'] for x in row['pieces'])
        limits[row['file']]=max(hi,limits.get(row['file'],0))
    for name,n in limits.items():
        buf=stack.enter_context(mmap.mmap(-1,n,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS));banks[name]=ct.addressof(ct.c_char.from_buffer(buf))
    for row in manifest['samples']:
        source=root/(row['pack']+'.pack' if packed else row['file']);handle=descriptors.get(source)
        if handle is None:
            handle=stack.enter_context(source.open('rb',buffering=0));descriptors[source]=handle
            if packed: assert source.stat().st_size==row['pack_bytes']
        spans=[];digest=sha256()
        for piece in row['pieces']:
            lo=piece['logical_offset'];n=piece['bytes'];key=(row['file'],lo,n);address=banks[row['file']]+lo
            if key not in seen:
                data=os.pread(handle.fileno(),n,piece['pack_offset'] if packed else lo);assert len(data)==n
                ct.memmove(address,data,n);seen.add(key)
            digest.update(ct.string_at(address,n));spans.append(Span(address,n))
        assert digest.hexdigest()==row['sha256'] and sum(x.bytes for x in spans)==row['bytes']
        rows.append(((Span*len(spans))(*spans),row['bytes'],row['sha256']))
    return rows

class Transfers:
    def __init__(self,stack,capacity):
        lib=ct.CDLL('/usr/local/cuda/lib64/libcudart.so')
        signatures={'cudaHostAlloc':[ct.POINTER(PTR),ct.c_size_t,ct.c_uint], 'cudaFreeHost':[PTR],
                    'cudaMalloc':[ct.POINTER(PTR),ct.c_size_t],'cudaFree':[PTR],
                    'cudaStreamCreateWithFlags':[ct.POINTER(PTR),ct.c_uint], 'cudaStreamDestroy':[PTR],
                    'cudaEventCreateWithFlags':[ct.POINTER(PTR),ct.c_uint],'cudaEventDestroy':[PTR],
                    'cudaEventRecord':[PTR,PTR],'cudaEventSynchronize':[PTR],'cudaMemcpyAsync':[PTR,PTR,ct.c_size_t,ct.c_int,PTR],
                    'cudaMemcpy':[PTR,PTR,ct.c_size_t,ct.c_int],'cudaStreamSynchronize':[PTR]}
        self.calls={k:bind(lib,k,args,ct.c_int) for k,args in signatures.items()}
        def create(name,destructor,*args):
            ptr=PTR();self.call(name,ct.byref(ptr),*args);stack.callback(self.call,destructor,ptr);return ptr
        self.stream=create('cudaStreamCreateWithFlags','cudaStreamDestroy',1)
        self.host=[create('cudaHostAlloc','cudaFreeHost',capacity,0).value for _ in range(2)]
        self.device=[create('cudaMalloc','cudaFree',capacity) for _ in range(2)]
        self.events=[create('cudaEventCreateWithFlags','cudaEventDestroy',2) for _ in range(2)]
        self.used=[False,False]
        stack.callback(self.call,'cudaStreamSynchronize',self.stream)
    def call(self,name,*args):
        err=self.calls[name](*args)
        if err: raise RuntimeError(f'{name} CUDA status {err}')
    def wait(self,i):
        if self.used[i]: self.call('cudaEventSynchronize',self.events[i])
        self.used[i]=False
    def send(self,i,n):
        self.call('cudaMemcpyAsync',self.device[i],self.host[i],n,1,self.stream)
        self.call('cudaEventRecord',self.events[i],self.stream);self.used[i]=True
    def verify(self,i,n,expected):
        self.wait(i);back=ct.create_string_buffer(n)
        self.call('cudaMemcpy',back,self.device[i],n,2)
        assert sha256(back.raw).hexdigest()==expected

def worker_ticks():
    rows={}
    for d in Path('/proc/self/task').iterdir():
        try:
            if (d/'comm').read_text().strip()=='memra-wave-copy':
                fields=(d/'stat').read_text().rsplit(')',1)[1].split()
                rows[d.name]=(int(fields[11])+int(fields[12]),sorted(os.sched_getaffinity(int(d.name))))
        except (FileNotFoundError,ProcessLookupError):
            continue
    return rows

def measure(here,root,packed,cuda,cpus=''):
    manifest=json.loads((here/'fixture.json').read_bytes());smoke=guard(here/'gather-vector.so',cpus)
    with ExitStack() as stack:
        wide,gather=team(stack,here/'gather-vector.so',cpus); rows=sources(stack,manifest,root,packed)
        capacity=max(n for _,n,_ in rows);engine=Transfers(stack,capacity) if cuda else None
        if engine: destinations=engine.host
        else:
            banks=[stack.enter_context(mmap.mmap(-1,capacity)) for _ in range(2)]
            destinations=[ct.addressof(ct.c_char.from_buffer(buffer)) for buffer in banks]
        for dest in destinations: ct.memset(dest,0,capacity)
        def sweep(mode,dma,check=False):
            before=resource.getrusage(resource.RUSAGE_SELF);start=time.perf_counter_ns();cpu=time.process_time_ns();wait=prep=0
            for j,(spans,n,expected) in enumerate(rows):
                i=j%2;t=time.perf_counter_ns()
                if dma:engine.wait(i)
                ready=time.perf_counter_ns();wait+=ready-t
                assert gather(spans,destinations[i],n,mode)
                prep+=time.perf_counter_ns()-ready
                if dma:engine.send(i,n)
                if check:
                    assert sha256(ct.string_at(destinations[i],n)).hexdigest()==expected
                    if dma:engine.verify(i,n,expected)
            if dma:
                t=time.perf_counter_ns();engine.wait(0);engine.wait(1);wait+=time.perf_counter_ns()-t
            wall=time.perf_counter_ns()-start;consumed=time.process_time_ns()-cpu;after=resource.getrusage(resource.RUSAGE_SELF)
            return dict(wall_ns=wall,prepare_ns=prep,host_wait_ns=wait,cpu_ns=consumed,minor_faults=after.ru_minflt-before.ru_minflt,
                        major_faults=after.ru_majflt-before.ru_majflt,voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,involuntary_switches=after.ru_nivcsw-before.ru_nivcsw)
        modes=(False,True) if wide else (False,)
        output={}
        for dma in ((False,True) if engine else (False,)):
            for mode in modes: sweep(mode,dma,True)
            first=worker_ticks();assert len(first)==4
            records=[];paired=[]
            for block in range(6):
                order=modes if block%2==0 else modes[::-1]; times={}
                for mode in order:
                    sample=sweep(mode,dma);records.append(dict(block=block,mode='avx512' if mode else 'avx2',**sample));times[mode]=sample['wall_ns']
                if wide:paired.append(times[False]/times[True])
            last=worker_ticks();assert first.keys()==last.keys()
            for mode in modes: sweep(mode,dma,True)
            output['pipelined_h2d' if dma else 'host_only']=dict(records=records,paired_wall_speedups=paired,
                median_paired_speedup=median(paired) if paired else None,worker_ticks={k:last[k][0]-v[0] for k,v in first.items()},
                masks={k:v[1] for k,v in first.items()},tick_hz=os.sysconf('SC_CLK_TCK'))
        return dict(checkpoint=manifest['checkpoint'],wave_sha256=[r[2] for r in rows],bytes_per_sweep=sum(r[1] for r in rows),
                    preflight=smoke,measurements=output,scope='Repeated real 3- and 4-bit temporary-wave bytes at original virtual offsets, two reusable destination banks and four native workers. GPU phase includes final H2D completion. Serving throughput requires a separate C4 crossover.')
