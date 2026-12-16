#!/usr/bin/env python3
"""Decode-step anatomy from an nsys sqlite export. Steps are delimited by a per-layer marker kernel that runs
<per_step> times per decode step (default q4e_sdpa_fd_combine, 10 QSA layers). usage: decode_anatomy.py <sqlite> [marker] [per_step] [steps]"""
import sqlite3, sys, collections, statistics as st
db = sqlite3.connect(sys.argv[1]); marker = sys.argv[2] if len(sys.argv) > 2 else 'q4e_sdpa_fd_combine'
per = int(sys.argv[3]) if len(sys.argv) > 3 else 10; nsteps = int(sys.argv[4]) if len(sys.argv) > 4 else 100
names = dict(db.execute('select id, value from StringIds'))
ks = db.execute('select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start').fetchall()
ms = [k[0] for k in ks if names[k[2]] == marker]
bounds = ms[::per][-(nsteps+1):]
steps = []
agg = collections.defaultdict(lambda: [0, 0]); gaps = []
for a, b in zip(bounds, bounds[1:]):
    sk = [k for k in ks if a <= k[0] < b]
    busy = sum(k[1]-k[0] for k in sk); steps.append((b-a, busy, len(sk)))
    for x, y in zip(sk, sk[1:]): gaps.append(y[0]-x[1])
    for k in sk: agg[names[k[2]]][0] += k[1]-k[0]; agg[names[k[2]]][1] += 1
n = len(steps)
w = st.median(s[0] for s in steps)/1e3; bz = st.median(s[1] for s in steps)/1e3; kc = st.median(s[2] for s in steps)
print(f'steps {n}: wall {w:.0f} us/step ({1e6/w:.1f} tok/s), kernel busy {bz:.0f} us ({100*bz/w:.0f}%), {kc:.0f} kernels/step, mean kernel {bz/kc:.1f} us, idle {w-bz:.0f} us/step')
gp = sorted(gaps); print(f'inter-kernel gap: median {gp[len(gp)//2]/1e3:.1f} us, p90 {gp[int(len(gp)*.9)]/1e3:.1f} us, sum/step {sum(g for g in gaps if g>0)/n/1e3:.0f} us')
tot = sum(v[0] for v in agg.values())
print(f'{"kernel":52s} {"us/step":>8s} {"calls":>6s} {"us/call":>8s} {"%busy":>6s}')
for nme, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:32]:
    print(f'{nme[:52]:52s} {t/n/1e3:8.1f} {c/n:6.1f} {t/c/1e3:8.1f} {100*t/tot:6.1f}')
