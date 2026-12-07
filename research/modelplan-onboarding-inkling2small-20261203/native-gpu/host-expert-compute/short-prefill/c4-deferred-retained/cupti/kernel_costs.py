"""Attribute each measured CUDA prefill window to physical kernel symbols and H2D intervals."""
from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def merged(items):
    result = []
    for a,b in sorted(items):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0],max(b,result[-1][1]))
        else:
            result.append((a,b))
    return result


def duration(intervals):
    return sum(b-a for a,b in intervals)


def common_time(left,right):
    i = j = total = 0
    while i < len(left) and j < len(right):
        a,b = left[i]
        c,d = right[j]
        total += max(0,min(b,d)-max(a,c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def attribute(folder):
    profile = json.loads((folder/'profile.json').read_bytes())
    matches = []
    for p in folder.glob('load-*/activity.tsv'):
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() == profile['activity_sha256']:
                matches.append(p)
    assert len(matches) == 1
    windows = sorted(profile['hardware'].values(),key=lambda r:r['start_ns'])
    starts = [w['start_ns'] for w in windows]
    assert all(w['end_ns'] <= s for w,s in zip(windows,starts[1:]))
    sets = {v['arm']:defaultdict(list) for v in windows}
    with matches[0].open() as raw:
        for line in raw:
            if line.startswith('#'):
                continue
            a,b,device,_,direction,_,symbol = line.rstrip().split('\t')
            a,b = int(a),int(b)
            index = bisect_right(starts,a)-1
            if index < 0 or a >= windows[index]['end_ns']:
                continue
            window = windows[index]
            assert a <= b <= window['end_ns'] and device == '0'
            group = ('h2d' if direction=='1' else 'other_copy') if symbol=='memcpy' else symbol
            sets[window['arm']][group].append((a,b))
    symbols = sorted({k for v in sets.values() for k in v if k not in ('h2d','other_copy')})
    assert symbols
    names = subprocess.check_output(['c++filt',*symbols],text=True).splitlines()
    demangled = dict(zip(symbols,names,strict=True))
    out = {}
    for window in windows:
        work = sets[window['arm']]
        h2d = merged(work.pop('h2d',[]))
        copies = work.pop('other_copy',[])
        kernels = merged([pair for intervals in work.values() for pair in intervals])
        shared = common_time(h2d,kernels)
        wall = window['wall_ns']
        assert (duration(h2d),duration(kernels),shared) == (
            window['gpu_h2d_active_ns'],window['gpu_kernel_active_ns'],window['kernel_h2d_overlap_ns'])
        idle = wall-duration(merged(h2d+kernels+copies))
        assert idle == window['wall_without_recorded_kernel_or_copy_ns']
        costs = []
        for symbol,intervals in work.items():
            spans = merged(intervals)
            active = duration(spans)
            costs.append(dict(symbol=demangled[symbol], calls=len(intervals), active_ms=active/1e6,
                              outside_h2d_ms=(active-common_time(spans,h2d))/1e6))
        out[window['arm']] = dict(wall_ms=wall/1e6,kernel_only_vs_h2d_ms=(duration(kernels)-shared)/1e6,
                                  h2d_only_vs_kernels_ms=(duration(h2d)-shared)/1e6,
                                  simultaneous_kernel_h2d_ms=shared/1e6,no_recorded_gpu_activity_ms=idle/1e6,
                                  kernels=sorted(costs,key=lambda v:-v['outside_h2d_ms']))
    return dict(run_sha256=profile['run_sha256'],activity_sha256=profile['activity_sha256'],arms=out)


if __name__ == '__main__':
    print(json.dumps(attribute(Path(sys.argv[1]))))
