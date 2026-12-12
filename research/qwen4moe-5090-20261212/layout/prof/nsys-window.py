#!/usr/bin/env python3
"""Window an nsys sqlite export to the ladder (after the last >=100 MB HtoD, i.e. after load and
expert promotion) and report GPU busy/idle per second, gaps between GPU ops, memset/memcpy traffic
and the top kernels inside the window. Usage: nsys-window.py <p7.sqlite>"""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1])
q = lambda s: db.execute(s).fetchall()
names = dict(q("select id, value from StringIds"))
kern = q("select start, end, coalesce(demangledName, shortName) from CUPTI_ACTIVITY_KIND_KERNEL")
mcpy = q("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY")
mset = q("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMSET")
big = [e for s, e, b, k in mcpy if k == 1 and b >= 100 * 2**20]
t0 = max(big) if big else min(s for s, _, _ in kern)
t1 = max(e for _, e, _ in kern)
print(f"window {(t1-t0)/1e9:.2f}s after last >=100MB HtoD")
ops = [(s, e, 'K', names.get(n, str(n))) for s, e, n in kern if s >= t0]
ops += [(s, e, 'C%d' % k, b) for s, e, b, k in mcpy if s >= t0]
ops += [(s, e, 'S', b) for s, e, b in mset if s >= t0]
ops.sort()
# busy = union of intervals
busy = 0; cur_s = cur_e = None; gaps = []
for s, e, kind, _ in ops:
    if cur_e is None:
        cur_s, cur_e = s, e
    elif s > cur_e:
        busy += cur_e - cur_s; gaps.append(s - cur_e); cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
if cur_e: busy += cur_e - cur_s
print(f"GPU busy {busy/1e9:.2f}s of {(t1-t0)/1e9:.2f}s = {100*busy/(t1-t0):.1f}%; idle gaps n={len(gaps)} total {sum(gaps)/1e9:.2f}s")
hist = collections.Counter()
for g in gaps:
    hist['<5us' if g < 5e3 else '5-20us' if g < 2e4 else '20-100us' if g < 1e5 else '0.1-1ms' if g < 1e6 else '>1ms'] += g
for k in ['<5us','5-20us','20-100us','0.1-1ms','>1ms']:
    print(f"  gaps {k:9s} {hist[k]/1e9:7.3f}s")
print("per-second GPU busy% (window):")
buckets = collections.Counter()
for s, e, kind, _ in ops:
    a = s
    while a < e:
        b = min(e, t0 + ((a - t0) // 10**9 + 1) * 10**9)
        buckets[(a - t0) // 10**9] += b - a; a = b
print("  " + " ".join(f"{int(100*buckets[i]/1e9)}" for i in range(int((t1-t0)//1e9)+1)))
ms = [(e - s, b) for s, e, k, b in ops if k == 'S']
print(f"memset in window: n={len(ms)} bytes={sum(b for _, b in ms)/2**30:.2f}GiB time={sum(d for d, _ in ms)/1e9:.3f}s")
for k, label in (('C1', 'HtoD'), ('C2', 'DtoH'), ('C8', 'DtoD')):
    c = [(e - s, b) for s, e, kk, b in ops if kk == k]
    print(f"{label} in window: n={len(c)} bytes={sum(b for _, b in c)/2**20:.1f}MiB time={sum(d for d, _ in c)/1e9:.3f}s")
agg = collections.defaultdict(lambda: [0, 0])
for s, e, kind, n in ops:
    if kind == 'K':
        agg[n][0] += e - s; agg[n][1] += 1
tot = sum(v[0] for v in agg.values())
print(f"kernels in window: n={sum(v[1] for v in agg.values())} time={tot/1e9:.2f}s")
for n, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:14]:
    print(f"  {t/1e9:7.3f}s {100*t/tot:5.1f}% n={c:6d} avg={t/c/1e3:8.1f}us {n[:70]}")
