import json, sys, math
def rows(f): return [json.loads(l) for l in open(f) if l.startswith('{') and '"kind":"config"' not in l]
def rate(r):
    s = r.get('spec') or {}
    if s and s.get('round_wall_ms'):
        last = s['round_wall_ms'][-1][1]; first = s['first_token_ms']
        return (r['processed'] - 1) / max(1e-9, (last - first) / 1000)
    t = r.get('token_times_s') or []
    return (len(t) - 1) / max(1e-9, t[-1] - t[0]) if len(t) > 1 else float('nan')
for f in sys.argv[1:]:
    R = rows(f)
    if not R: print(f, 'empty'); continue
    rs = [rate(r) for r in R]
    g = math.exp(sum(math.log(x) for x in rs) / len(rs))
    doc = [x for r, x in zip(R, rs) if str(r.get('name','')).startswith('doc')]
    ch = [x for r, x in zip(R, rs) if str(r.get('name','')).startswith('chat')]
    gm = lambda v: math.exp(sum(math.log(x) for x in v) / len(v)) if v else float('nan')
    acc = sum((r.get('spec') or {}).get('accepted', 0) for r in R); rounds = sum((r.get('spec') or {}).get('rounds', 0) for r in R)
    toks = sum(r['processed'] for r in R)
    tail = f' tok/round {(acc + rounds) / rounds:.2f}' if rounds else ''
    print(f'{f}: n={len(R)} geomean {g:.1f} tok/s (docs {gm(doc):.1f}, chat {gm(ch):.1f}) tokens {toks}{tail}')
