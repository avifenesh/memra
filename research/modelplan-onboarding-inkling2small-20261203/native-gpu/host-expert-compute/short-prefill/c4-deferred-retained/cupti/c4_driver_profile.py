import mmap
import os
from pathlib import Path
import struct
import time


def clocks(pid):
    def sample(path):
        fields = path.read_text().rsplit(')', 1)[1].split()
        return [int(fields[i]) for i in (11, 12, 19)]
    root = Path('/proc') / str(pid)
    return dict(process=sample(root/'stat'), main=sample(root/'task'/str(pid)/'stat'))


def mark(proc, marker, window, fn):
    assert 1 <= window <= 8
    before = clocks(proc.pid)
    with marker.open('r+b') as f, mmap.mmap(f.fileno(), 4) as shared:
        struct.pack_into('=I', shared, 0, window)
        start = time.monotonic_ns()
        try:
            value = fn()
        finally:
            end = time.monotonic_ns()
            struct.pack_into('=I', shared, 0, 0)
    after = clocks(proc.pid)
    ticks = os.sysconf('SC_CLK_TCK')
    result = dict(start_ns=start, end_ns=end, clock_tick_ns=1e9/ticks)
    for thread in ('process', 'main'):
        a, b = before[thread], after[thread]
        assert a[2] == b[2] and all(y >= x for x,y in zip(a,b))
        result[thread+'_cpu_ns'] = round((sum(b[:2])-sum(a[:2]))*1e9/ticks)
    return value, result


def union(intervals):
    merged=[]
    for start,end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1],end)
        else:
            merged.append([start,end])
    return sum(end-start for start,end in merged)


def report(dest, windows):
    host = {number:[] for number in windows}
    done = False
    with (dest/'host.tsv').open() as f:
        for line in f:
            assert not done
            if line == '# end\n':
                done = True
                continue
            number,role,api,count,wall,cpu,cross = line.rstrip().split('\t')
            record = dict(thread=role,api=api,calls=int(count),wall_ns=int(wall),cpu_ns=int(cpu),crossed=int(cross))
            assert role in ('main','other') and record['calls'] > 0 and record['crossed'] == 0
            host[int(number)].append(record)
    assert done
    device = {number:{'kernels':[],'h2d':[],'other':[], 'h2d_bytes':0,'products':0,'activations':0} for number in windows}
    done = False
    with (dest/'activity.tsv').open() as f:
        for line in f:
            assert not done
            if line.startswith('#'):
                assert line.rstrip() == '# end\tdropped=0\tmalformed=0'
                done=True
                continue
            a,b,dev,_,direction,n,symbol=line.rstrip('\n').split('\t')
            a,b=int(a),int(b)
            for number,w in windows.items():
                if b <= w['start_ns'] or a >= w['end_ns']:
                    continue
                assert w['start_ns'] <= a <= b <= w['end_ns'] and int(dev)==0
                d=device[number]
                if symbol=='memcpy':
                    group='h2d' if direction=='1' else 'other'
                    if group=='h2d':d['h2d_bytes']+=int(n)
                else:
                    group='kernels'
                    d['products'] += int('selected_product' in symbol or 'routed_group_product' in symbol)
                    d['activations'] += int('ink2g_swiglu_kernel' in symbol)
                d[group].append((a,b))
                break
    assert done
    answer={}
    for number,w in windows.items():
        records=host[number]; dev=device[number]
        main=[r for r in records if r['thread']=='main']
        assert main and dev['products'] == 3*dev['activations'] and dev['activations']>0
        assert dev['h2d_bytes'] >= w['expert_bytes']
        driver_cpu=sum(r['cpu_ns'] for r in main)
        driver_wall=sum(r['wall_ns'] for r in main)
        duration=w['end_ns']-w['start_ns']
        assert driver_wall <= duration and driver_cpu <= w['main_cpu_ns']+2*w['clock_tick_ns']
        kernels,uploads,both=union(dev['kernels']),union(dev['h2d']),union(dev['kernels']+dev['h2d'])
        activity=union(dev['kernels']+dev['h2d']+dev['other'])
        answer[str(number)]=dict(w,wall_ns=duration,driver_cpu_ns=driver_cpu,driver_wall_ns=driver_wall,
            main_cpu_outside_driver_ns=w['main_cpu_ns']-driver_cpu, gpu_kernel_active_ns=kernels,
            gpu_h2d_active_ns=uploads,kernel_h2d_overlap_ns=kernels+uploads-both,
            wall_without_recorded_kernel_or_copy_ns=duration-activity,h2d_bytes=dev['h2d_bytes'],
            routed_subtiles=dev['activations'],routed_product_kernels=dev['products'],
            apis=sorted(records,key=lambda r:r['cpu_ns'],reverse=True))
    return answer
