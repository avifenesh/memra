"""Compare cut rules offline on full-width traces (cutoff 0: every drafted slot verified).

policy.py BASE_MS ROW_MS FIT.jsonl EVAL.jsonl...  (the fitted rule learns on FIT, everything is scored on EVAL)

A round of m verified proposals commits 1 + sum_{i<m} prod_{j<=i} min(1, p/q) tokens in expectation
and costs BASE + ROW * (m + 1). Each rule keeps slot j (j >= 1) while its statistic, computed from the
prefix, slot j's row and optionally slot j's token, is at or above c. With the verifier told, all are exact.
  drawn      prod q(x_i), i <= j            today's statistic
  drawn*max  prod_{i<j} q(x_i) * max q_j    before the draw
  max        prod max q_i                   before the draw
  mean       prod sum q_i^2                 before the draw
  fit        prod of a logistic estimate of P(accept) from q(x), max q, entropy and slot
  oracle     prod of the true acceptance    bound for any cumulative rule, not usable"""
import sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
def load(f):
    R = []
    for line in open(f):
        r = json.loads(line)
        if not r.get('q') or r['sent'] != r['path']: continue  # lookup rounds and short tails
        a = []
        for i, x in enumerate(r['path']):
            q = dict(map(tuple, r['q'][i])); p = dict(map(tuple, r['p'][i])); v = np.array(list(q.values()))
            a.append((min(1.0, p.get(x, 0.0) / q[x]), q[x], v.max(), (v * v).sum(), -(v * np.log(v)).sum()))
        R.append(a)
    n = max(map(len, R)); return np.array([a for a in R if len(a) == n])  # rounds x slots x 5
def feats(D):
    n = D.shape[1]; lx, lm, ent = np.log(D[..., 1]), np.log(D[..., 2]), D[..., 4]
    slot = np.broadcast_to(np.arange(n), lx.shape)
    F = [np.ones_like(lx), lx, lm, ent, lx * lm, lx ** 2, lm ** 2] + [(slot == k) * 1.0 for k in range(1, n)]
    return np.stack(F, -1)
def fit(D):
    # slot j matters only when the slots before it were accepted: weight by that survival
    X = feats(D); y = D[..., 0]; w = np.concatenate([np.ones((len(D), 1)), np.cumprod(y, 1)[:, :-1]], 1)
    X, y, w = X.reshape(-1, X.shape[-1]), y.ravel(), w.ravel(); b = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b)); g = X.T @ (w * (y - p)) - 1e-3 * b
        b += np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(len(b)), g)
    return b
def main():
    base, row = float(sys.argv[1]), float(sys.argv[2]); T = load(sys.argv[3]); E = [load(f) for f in sys.argv[4:]]
    b = fit(T); D = np.concatenate(E); N, n = D.shape[:2]
    acc, qx, qm, coll = (D[..., k] for k in range(4)); S = np.cumprod(acc, 1); toks = np.concatenate([np.ones((N, 1)), 1 + np.cumsum(S, 1)], 1)
    prev = lambda a: np.concatenate([np.ones((N, 1)), np.cumprod(a, 1)[:, :-1]], 1); est = 1 / (1 + np.exp(-feats(D) @ b))
    R = {'drawn': np.cumprod(qx, 1), 'drawn*max': prev(qx) * qm, 'max': np.cumprod(qm, 1), 'mean': np.cumprod(coll, 1), 'fit': np.cumprod(est, 1), 'oracle': S}
    print(f'{N} drafted rounds, {n} slots, {base} ms + {row} ms per row; mean acceptance by slot', np.round(acc.mean(0), 3), 'survival', np.round(S.mean(0), 3))
    boot = np.random.default_rng(0).integers(0, N, (200, N)); best = {}
    def score(st, c):
        keep = st >= c; keep[:, 0] = True; m = np.cumprod(keep, 1).sum(1); t = toks[np.arange(N), m]; return t, base + row * (m + 1), m
    for k, st in R.items():
        res = []
        for c in sorted({0, .1, .2, .3, .4, .5, .6, .7, .8, .9, *np.round(np.geomspace(.003, .95, 40), 3)}):
            t, ms, m = score(st, c); res.append((1000 * t.sum() / ms.sum(), round(float(c), 3), t.mean(), m.mean()))
        best[k] = max(res); show = sorted(res, reverse=True)[:1] + ([r for r in res if r[1] in (0, .2, .3, .4, .5, .6)] if k == 'drawn' else [])
        for r in show: print(f'{k:10s} c {r[1]:.3f}: {r[0]:6.1f} tok/s, {r[2]:.3f} tokens/round, {r[3]:.2f} verified/round')
    t0, m0, _ = score(R['drawn'], best['drawn'][1])
    for k in R:
        t, ms, _ = score(R[k], best[k][1]); d = [(t[i].sum() / ms[i].sum()) / (t0[i].sum() / m0[i].sum()) - 1 for i in boot]
        print(f'best {k} over best drawn: {100 * np.mean(d):+.2f}% [{100 * np.percentile(d, 2.5):+.2f}, {100 * np.percentile(d, 97.5):+.2f}]')
if __name__ == '__main__': main()
