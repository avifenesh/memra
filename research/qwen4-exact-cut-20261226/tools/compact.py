"""Traces (91 MB, named in raw/TRACES.sha256) -> the two tables in raw/ that recompute.py reads.
compact.py TRACE_DIR OUT_DIR

tokens.csv.gz  one line per emitted token whose target row is not one-hot:
  trace, round, slot, surprisal minus entropy, its variance under the target row,
  the drafter's probability of the token minus its mean under the target row, that variance
  (the last two only for slots with a drafted row, slot 1 and up)
slots.csv.gz   one line per drafted slot of every full round in the cutoff-0 traces:
  trace, round, slot, target probability of the drafted token, drafter probability of it,
  largest drafter probability of the row, sum of its squares, its entropy
round is the line number in the trace; trace-rounds.json holds the number of lines."""
import glob, gzip, io, json, math, os, sys
src, dst = sys.argv[1:]
f5 = lambda x: f'{x:.5g}'
out = lambda n: io.TextIOWrapper(gzip.GzipFile(f'{dst}/{n}.csv.gz', 'wb', 9, mtime=0), newline='\n')
rounds = {}
with out('tokens') as T, out('slots') as S:
    T.write('trace,round,slot,ds,vs,dq,vq\n'); S.write('trace,round,slot,p,q,qmax,qsq,qent\n')
    for f in sorted(glob.glob(src + '/*.jsonl')):
        name = os.path.basename(f)[:-6]
        for n, line in enumerate(open(f)):
            rounds[name] = n + 1
            r = json.loads(line); q = r.get('q')
            drafted = q and r['sent'] == r['path'][:len(r['sent'])]
            for i, y in enumerate(r['out']):
                p = dict(map(tuple, r['p'][i])); z = sum(p.values()); p = {k: v / z for k, v in p.items()}
                def term(g):
                    m = sum(p[k] * g(k) for k in p); v = sum(p[k] * g(k) ** 2 for k in p) - m * m
                    return (f5(g(y) - m), f5(v)) if v > 1e-12 else ('', '')
                a = term(lambda k: -math.log(p[k])); b = ('', '')
                if drafted and 1 <= i < len(q):
                    Q = dict(map(tuple, q[i])); b = term(lambda k: Q.get(k, 0.0))
                if a[0] or b[0]: T.write(','.join((name, str(n), str(i), *a, *b)) + '\n')
            if name.startswith('full-') and q and r['sent'] == r['path']:
                for i, x in enumerate(r['path']):
                    Q = dict(map(tuple, q[i])); p = dict(map(tuple, r['p'][i])); v = list(Q.values())
                    S.write(','.join((name, str(n), str(i), f5(p.get(x, 0.0)), f5(Q[x]), f5(max(v)), f5(sum(w * w for w in v)), f5(-sum(w * math.log(w) for w in v)))) + '\n')
json.dump(rounds, open(dst + '/trace-rounds.json', 'w'))
