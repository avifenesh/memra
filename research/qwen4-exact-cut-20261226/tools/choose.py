"""After the traces and timed runs: time per round = base + row * verified rows, fitted per drafter on the timed
requests; then the offline comparison of cut rules, and a confirmation plan where another cutoff of today's
rule promises more than 1%."""
import glob, json, os, subprocess, sys, numpy as np
R = os.path.expanduser('~/.cache/memra-exact-spec'); sys.path.insert(0, R + '/new'); import policy
cur = {'agentic': .6, 'radixark': .3, 'tether': .2}
rows = [json.loads(l) for f in glob.glob(R + '/results/plan[2-4]*.jsonl') if 'gpu' not in f for l in open(f)]
for d, c0 in cur.items():
    t = f'{R}/traces/full-after-{d}.jsonl'
    if not os.path.exists(t): print(d, 'no trace'); continue
    rs = [r for r in rows if f'-{d}-' in r['arm'] and r['spec'].get('rounds')]
    if len(rs) < 40: print(d, 'too few timed requests for a cost fit, using 7.0 + 0.25 ms'); base, per = 7.0, .25
    else:
        X = np.array([[r['spec']['rounds'], r['spec']['drafted'] + r['spec']['rounds']] for r in rs], float); y = np.array([1000 * r['decode_s'] for r in rs])
        w = 1 / X[:, 0]; (base, per), *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None); print(f'{d}: {base:.2f} ms + {per:.3f} ms per row, from {len(rs)} requests')
        if per <= 0 or base <= 0: print('  not a usable fit'); continue
    D = policy.load(t); h = len(D) // 2; A, B = D[:h], D[h:]
    acc, qx = B[..., 0], np.cumprod(B[..., 1], 1); S = np.cumprod(acc, 1); toks = np.concatenate([np.ones((len(B), 1)), 1 + np.cumsum(S, 1)], 1)
    def rate(D, c):
        q = np.cumprod(D[..., 1], 1) >= c; q[:, 0] = True; m = np.cumprod(q, 1).sum(1); s = np.cumsum(np.cumprod(D[..., 0], 1), 1)
        return 1000 * (1 + s[np.arange(len(D)), m - 1]).sum() / (base + per * (m + 1)).sum()
    grid = [round(x, 2) for x in np.arange(0, .96, .05)]; best = max(grid, key=lambda c: rate(A, c)); gain = rate(B, best) / rate(B, c0) - 1
    print(f'{d}: best cutoff on the first half {best}, on the second half {100 * gain:+.2f}% against {c0}')
    if gain > .01 and best != c0:
        a = lambda c, s: dict(bin='server-after', drafter=d, cutoff=c, arm=f'after-{d}-{c}', runs=[{'seed': s}])
        json.dump([a(c0, 6), a(best, 6), a(best, 7), a(c0, 7)], open(f'{R}/new/plan7-{d}.json', 'w')); print('  confirmation plan written')
    half = [f'{R}/traces/half{i}-{d}.jsonl' for i in (1, 2)]; L = open(t).readlines(); k = len(L) // 2
    for f, part in zip(half, (L[:k], L[k:])): open(f, 'w').writelines(part)
    print(subprocess.run([sys.executable, R + '/new/policy.py', str(base), str(per), *half], capture_output=True, text=True).stdout, flush=True)
    for f in half: os.remove(f)
