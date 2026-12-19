import csv, collections
g = list(csv.DictReader(open('out/p11t_cuda_gpu_trace.csv')))
for name in ('exl3_gu_tiles', 'exl3_bank_ilp', 'exl3_gu_inputs', 'exl3_sum_rows'):
    agg = collections.defaultdict(lambda: [0.0, 0])
    for r in g:
        if name in r['Name']:
            d = float(r['Duration (ns)'] or 0)
            if d > 100000: continue
            k = (r['GrdX'], r['GrdY'], r['GrdZ'], r['BlkX'])
            agg[k][0] += d; agg[k][1] += 1
    print('==', name)
    for k, (d, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:8]:
        print(f'   grid={k} n/step={c/270:6.2f} avg={d/c/1e3:6.2f}us tot={d/270/1e3:6.3f}ms')
