#!/usr/bin/env python3
"""Where a step's idle time goes: big inter-kernel gaps (with neighbours) and DtoH/HtoD copies per step.
usage: gap_anatomy.py <sqlite> [marker] [per_step] [steps] [gap_us=20]"""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); marker = sys.argv[2] if len(sys.argv) > 2 else 'q4e_sdpa_fd_combine'
per = int(sys.argv[3]) if len(sys.argv) > 3 else 10; nsteps = int(sys.argv[4]) if len(sys.argv) > 4 else 60
thr = float(sys.argv[5]) * 1e3 if len(sys.argv) > 5 else 20e3
names = dict(db.execute('select id, value from StringIds'))
ks = db.execute('select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start').fetchall()
ms = [k[0] for k in ks if names[k[2]] == marker]
b = ms[::per][-(nsteps+1):]; a0, a1 = b[0], b[-1]; n = len(b) - 1
win = [k for k in ks if a0 <= k[0] < a1]
gaps = collections.defaultdict(lambda: [0, 0])
tot_gap = 0
for x, y in zip(win, win[1:]):
    g = y[0] - x[1]
    if g > 0: tot_gap += g
    if g > thr:
        key = (names[x[2]][:40], names[y[2]][:40]); gaps[key][0] += g; gaps[key][1] += 1
print(f'{n} steps; idle {tot_gap/n/1e3:.0f} us/step; gaps > {thr/1e3:.0f} us: {sum(v[0] for v in gaps.values())/n/1e3:.0f} us/step')
for (p, q), (g, c) in sorted(gaps.items(), key=lambda x: -x[1][0])[:15]:
    print(f'  {g/n/1e3:7.0f} us/step  x{c/n:4.1f}  after {p}  ->  before {q}')
try:
    cp = db.execute('select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start').fetchall()
    kinds = {1: 'HtoD', 2: 'DtoH', 8: 'DtoD', 10: 'PtoP'}
    agg = collections.defaultdict(lambda: [0, 0, 0])
    for s, e, by, k in cp:
        if a0 <= s < a1: agg[kinds.get(k, str(k))][0] += 1; agg[kinds.get(k, str(k))][1] += by; agg[kinds.get(k, str(k))][2] += e - s
    for k, (c, by, t) in agg.items(): print(f'memcpy {k}: {c/n:.1f}/step, {by/n/1e3:.1f} KB/step, {t/n/1e3:.0f} us/step')
except sqlite3.Error as ex: print('no memcpy table', ex)
