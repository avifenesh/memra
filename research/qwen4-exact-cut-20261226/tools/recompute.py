"""The z scores and the cutoff replays from the tables in ../raw, without the traces: uv run --with numpy recompute.py
Prints them and compares every line with raw/exactness.txt, raw/choose.txt and raw/ratio.txt."""
import collections, contextlib, csv, glob, gzip, io, json, math, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); RAW = H + '/../raw'; sys.path.insert(0, H); import policy
bad = 0
def show(text, name):
    global bad; have = set(open(f'{RAW}/{name}').read().splitlines())
    for l in text.splitlines():
        ok = l in have; bad += not ok; print('  ' if ok else '! ', l, sep='')
def rows(n):
    it = csv.reader(gzip.open(f'{RAW}/{n}.csv.gz', 'rt')); next(it); return it
print('== exactness.txt: under an exact sampler each z is about N(0, 1)')
A = collections.defaultdict(lambda: [[0, 0., 0.], [0, 0., 0.]])
for name, _, _, *v in rows('tokens'):
    for t, d, w in ((0, *v[:2]), (1, *v[2:])):
        if d: a = A[name][t]; a[0] += 1; a[1] += float(d); a[2] += float(w)
z = {}
for name, ts in A.items():
    z[name] = ts[0][1] / math.sqrt(ts[0][2])
    show(' | '.join([name] + [f'{n}: n {c} mean {d / c:+.5f} se {math.sqrt(w) / c:.5f} z {d / math.sqrt(w):+.2f}' for n, (c, d, w) in zip(('surprisal-entropy', 'q-tilt slots>=1'), ts)]), 'exactness.txt')
chi = sum(v * v for k, v in z.items() if '-after-' in k); h = chi / 2  # chi-square tail at 6 degrees of freedom
print(f'   surprisal minus entropy over the six traces of the fixed code: chi-square {chi:.1f}, p {math.exp(-h) * (1 + h + h * h / 2):.2f}')
D = collections.defaultdict(lambda: collections.defaultdict(list)); count = json.load(open(RAW + '/trace-rounds.json'))
for name, n, _, p, q, *rest in rows('slots'): D[name][int(n)].append((min(1.0, float(p) / float(q)), float(q), *map(float, rest)))
def load(key):  # 'drafter' for all full rounds, 'drafter#1' and 'drafter#2' for the halves of the trace
    d, _, half = key.partition('#'); name = 'full-after-' + d; k = count[name] // 2
    R = [a for n, a in D[name].items() if not half or (n < k) == (half == '1')]; m = max(map(len, R)); return np.array([a for a in R if len(a) == m])
policy.load = load
def rate(E, c, base, per):
    q = np.cumprod(E[..., 1], 1) >= c; q[:, 0] = True; m = np.cumprod(q, 1).sum(1); s = np.cumsum(np.cumprod(E[..., 0], 1), 1)
    return (1 + s[np.arange(len(E)), m - 1]).sum() / (base + per * (m + 1)).sum()
timed = [json.loads(l) for f in glob.glob(RAW + '/plan[2-4]*.jsonl') if 'gpu' not in f for l in open(f)]
print('== choose.txt: the cost per round and the cut rules')
for d, c0 in (('agentic', .6), ('radixark', .3), ('tether', .2)):
    rs = [r for r in timed if f'-{d}-' in r['arm'] and r['spec'].get('rounds')]; base, per = 7.0, .25
    if len(rs) < 40: show(f'{d} too few timed requests for a cost fit, using 7.0 + 0.25 ms', 'choose.txt')
    else:
        X = np.array([[r['spec']['rounds'], r['spec']['drafted'] + r['spec']['rounds']] for r in rs], float); y = np.array([1000 * r['decode_s'] for r in rs])
        w = 1 / X[:, 0]; (base, per), *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        show(f'{d}: {base:.2f} ms + {per:.3f} ms per row, from {len(rs)} requests', 'choose.txt')
    E = load(d); a, b = E[:len(E) // 2], E[len(E) // 2:]; best = max([round(x, 2) for x in np.arange(0, .96, .05)], key=lambda c: rate(a, c, base, per))
    show(f'{d}: best cutoff on the first half {best}, on the second half {100 * (rate(b, best, base, per) / rate(b, c0, base, per) - 1):+.2f}% against {c0}', 'choose.txt')
    sys.argv = ['policy.py', str(base), str(per), d + '#1', d + '#2']
    with contextlib.redirect_stdout(io.StringIO()) as o: policy.main()
    show(o.getvalue(), 'choose.txt')
print('== ratio.txt: the best cutoff by base / row cost')
for d, c0 in (('agentic', .6), ('radixark', .3)):
    E = load(d); grid = [0, .1, .2, .3, .4, .5, .55, .6, .7, .8, .9]
    for ratio in (2.6, 3, 4, 5, 6, 8):
        v = [rate(E, c, ratio, 1) for c in grid]; b = v[grid.index(c0)]
        show(f'{d} base/row {ratio} ' + ' '.join(f'{c}:{100 * (x / b - 1):+.1f}' for c, x in zip(grid, v)) + f' best {grid[int(np.argmax(v))]}', 'ratio.txt')
print('every line equals the receipt' if not bad else f'{bad} lines differ (marked !)'); sys.exit(bad > 0)
