import json, sys, math
for f in sys.argv[1:]:
    try: rows = [json.loads(l) for l in open(f) if l.strip()]
    except FileNotFoundError: continue
    rs = [r for r in rows if r.get('kind') != 'config']
    rates = []; acc = dr = rounds = 0; dms = vms = 0.0
    for r in rs:
        s = r.get('spec') or {}
        n = r['processed']
        if r['token_times_s']:
            tt = r['token_times_s']; rates.append((len(tt) - 1) / (tt[-1] - tt[0]))
        elif s.get('round_wall_ms'):
            last = s['round_wall_ms'][-1][1]; first = s['first_token_ms']
            rates.append((n - 1) / ((last - first) / 1000))
        acc += s.get('accepted', 0); dr += s.get('drafted', 0); rounds += s.get('rounds', 0)
        dms += s.get('draft_ms', 0); vms += s.get('verify_ms', 0)
    g = math.exp(sum(map(math.log, rates)) / len(rates)) if rates else 0
    print(f"{f}: n={len(rs)} decode_geomean={g:.1f} range=[{min(rates):.1f},{max(rates):.1f}] acc={acc}/{dr} rounds={rounds} tok/round={(acc+rounds)/rounds if rounds else 1:.2f} draft_ms/round={dms/rounds if rounds else 0:.2f} verify_ms/round={vms/rounds if rounds else 0:.2f}")
