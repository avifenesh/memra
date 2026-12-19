import csv, collections
g = list(csv.DictReader(open('out/p11t_cuda_gpu_trace.csv')))
cols = list(g[0].keys())
bcol = next((c for c in cols if 'Bytes' in c), None)
ev = sorted((int(r['Start (ns)']), float(r['Duration (ns)'] or 0), r['Name'][:50], r.get(bcol, '') if bcol else '', r.get('Strm','')) for r in g if r['Name'])
STEPS = 270
end = ev[0][0] + ev[0][1]; prev = ev[0]
tot = 0.0; big = collections.defaultdict(lambda: [0.0, 0, collections.Counter()])
for e in ev[1:]:
    gap = e[0] - end
    if 0 < gap < 2e6:
        tot += gap
        if gap >= 3000:
            k = prev[2].split('(')[0] + ' -> ' + e[2].split('(')[0]
            big[k][0] += gap; big[k][1] += 1; big[k][2][(prev[3], e[3])] += 1
    if e[0] + e[1] > end:
        end = e[0] + e[1]; prev = e
print('bytes col', bcol, 'cols', cols[:14])
print('true idle ms/step', round(tot / STEPS / 1e6, 3))
for k, (d, c, sz) in sorted(big.items(), key=lambda x: -x[1][0])[:12]:
    print(f'{d/STEPS/1e3:7.1f} us/step n/step={c/STEPS:5.2f} avg={d/c/1e3:6.1f}us  {k}  sizes={sz.most_common(3)}')
