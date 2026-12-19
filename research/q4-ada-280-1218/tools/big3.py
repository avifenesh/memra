import csv, collections
g = list(csv.DictReader(open('out/p11t_cuda_gpu_trace.csv')))
for name in ('qmatvec_w8s_f32','qmatvec_w8s_mma4_f32','qmatvec_w4s_mma4_f32','hc_diet_stage23_mt_f32','hc_diet_stage1_mt_f32','qwen4exp_route_topk_f32','qmatvec_bf16w_mt_f32'):
    agg = collections.defaultdict(lambda: [0.0, 0])
    for r in g:
        if r['Name'].startswith(name+'(') or r['Name'] == name:
            d = float(r['Duration (ns)'] or 0)
            if d > 100000: continue
            k = (r['GrdX'], r['GrdY'], r['GrdZ'], r['BlkX'])
            agg[k][0] += d; agg[k][1] += 1
    print('==', name)
    for k, (d, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:6]:
        print(f'   grid={k} n/step={c/270:6.1f} avg={d/c/1e3:6.2f}us tot={d/270/1e3:6.3f}ms')
