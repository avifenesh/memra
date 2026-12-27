"""results/*.jsonl -> per arm and seed: geometric mean of per-prompt decode tok/s, total tok/s, tokens per
round, drafted per round, ms per round; greedy arms: which prompts gave the same text as each other arm."""
import collections, json, math, sys
print("""WHAT THIS FILE MEASURES (memra lane "exact cut", written by measure.sh, no agent involved)
Model Qwen4-35B-A3B EXL3 on one RTX 5090 laptop GPU (not the RTX 4090 of the published numbers), context 24576,
24 prompts, up to 1024 new tokens each, one request at a time. Sampled = temperature 1.0, top_p 0.95, top_k 20.
Arms: before = 34686ca839 (old cut), after = 6e966d93b2 (fix; same server code as the branch head), main =
dbecd40e61, match = after with MEMRA_Q4E_SPEC_RS=0. Name = arm-drafter-cutoff. agentic = fine-tuned DFlash2,
radixark = published DFlash2. full-* = cutoff 0 traces, cut-* = traced runs at the served cutoff.
Traced runs (full-, cut-) write a file per round, so their tok/s are NOT speed results.
Speed: compare before and after per drafter from the other arms; see the temperature and clock table, a
throttled run is not comparable. "surprisal minus entropy" is 0 on average for an exact sampler.
State of the campaign: logs/measure.txt. Missing arms were not run.
""")
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
arms = collections.OrderedDict()
for r in rows: arms.setdefault((r['arm'], r['greedy']), {}).setdefault(r['seed'], []).append(r)
def stat(rs):
    g = math.exp(sum(math.log((r['n'] - 1) / r['decode_s']) for r in rs if r['n'] > 32) / max(1, sum(r['n'] > 32 for r in rs)))
    n, t = sum(r['n'] for r in rs), sum(r['decode_s'] for r in rs)
    k = lambda x: sum(r['spec'].get(x, 0) for r in rs)
    rd = max(k('rounds'), 1)
    return g, n / t, n / rd, k('drafted') / rd, k('accepted') / rd, 1000 * t / rd, n
print('arm | seed | geomean tok/s | total tok/s | tokens/round | verified/round | accepted/round | ms/round | tokens')
for (a, gr), seeds in arms.items():
    S = []
    for s, rs in sorted(seeds.items()):
        x = stat(rs); S.append(x)
        print(f"{a}{' greedy' if gr else ''} | {s} | {x[0]:.1f} | {x[1]:.1f} | {x[2]:.3f} | {x[3]:.2f} | {x[4]:.3f} | {x[5]:.2f} | {x[6]}")
    if len(S) > 1:
        m = [sum(c) / len(S) for c in zip(*S)]; sd = (sum((x[0] - m[0]) ** 2 for x in S) / (len(S) - 1)) ** .5
        print(f"{a} | mean | {m[0]:.1f} (sd {sd:.1f}) | {m[1]:.1f} | {m[2]:.3f} | {m[3]:.2f} | {m[4]:.3f} | {m[5]:.2f} |")
for kind in ('doc', 'chat', 'code', 'math', 'prose'):
    line = []
    for (a, gr), seeds in arms.items():
        rs = [r for s in seeds.values() for r in s if r['kind'] == kind]
        if rs and not gr: line.append(f"{a} {stat(rs)[0]:.1f}")
    if line: print(kind, '|', ' | '.join(line))
sam = {a: {(r['seed'], r['name']): r['sha'] for rs in s.values() for r in rs} for (a, g), s in arms.items() if not g}
for x in sam:
    for y in sam:
        c = set(sam[x]) & set(sam[y])
        if x < y and c and x.split('-', 1)[-1] == y.split('-', 1)[-1]: print(f'sampled text identical at equal seeds {x} vs {y}: {sum(sam[x][k] == sam[y][k] for k in c)}/{len(c)}')
gre = {a: {r['name']: r['sha'] for rs in s.values() for r in rs} for (a, g), s in arms.items() if g}
names = list(gre)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        c = set(gre[names[i]]) & set(gre[names[j]]); same = sum(gre[names[i]][k] == gre[names[j]][k] for k in c)
        print(f'greedy text identical {names[i]} vs {names[j]}: {same}/{len(c)}')
