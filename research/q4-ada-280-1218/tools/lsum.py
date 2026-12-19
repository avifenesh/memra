import json, sys
for f in sys.argv[1:]:
    for l in open(f):
        if not l.startswith('{'): continue
        r = json.loads(l)
        if r.get('kind') == 'config': continue
        s = r.get('spec') or {}
        tt = r.get('token_times_s') or []
        if tt:
            dec = (len(tt) - 1) / (tt[-1] - tt[0]); ttft = tt[0]
        elif s.get('round_wall_ms'):
            last = s['round_wall_ms'][-1][1]; first = s['first_token_ms']
            dec = (r['processed'] - 1) / ((last - first) / 1000); ttft = first / 1000
        else:
            dec = 0; ttft = 0
        tpr = (s.get('accepted', 0) + s.get('rounds', 0)) / s['rounds'] if s.get('rounds') else 1
        print(f"{f}: {r.get('name')} prompt={r['prompt']} ttft={ttft:.2f}s prefill={r['prompt']/ttft if ttft else 0:.0f} tok/s decode={dec:.1f} tok/s tok/round={tpr:.2f} free={r.get('free_bytes',0)/2**30:.2f} GiB")
