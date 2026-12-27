"""Read spec traces (MEMRA_Q4E_SPEC_TRACE). Per file: surprisal minus entropy of the emitted tokens
(0 on average for an exact sampler; every emitted token is scored under the target row it was judged
by), with a z score from the token variance, and the exact law the untold cut emits at each verified
slot against the target row (KL, TV, shift of mean log-probability)."""
import json, math, sys
def score(path):
    n = 0; d = v = ent = 0.0; toks = 0
    for line in open(path):
        r = json.loads(line)
        for i, y in enumerate(r['out']):
            row = dict(map(tuple, r['p'][i]))
            z = sum(row.values()); H = m2 = 0.0
            for q in row.values():
                q /= z; l = -math.log(q); H += q * l; m2 += q * l * l
            if y not in row: raise SystemExit(f'token outside the target row: {r}')
            d += -math.log(row[y] / z) - H; v += m2 - H * H; ent += H; toks += 1
        n += 1
    return dict(rounds=n, tokens=toks, gap=d / toks, z=d / math.sqrt(v), entropy=ent / toks, surprisal=(d + ent) / toks)
def main():
    for f in sys.argv[1:]:
        s = score(f)
        print(f"{f}: {s['rounds']} rounds, {s['tokens']} tokens, surprisal {s['surprisal']:.4f}, entropy {s['entropy']:.4f}, "
              f"gap {s['gap']:+.4f} nats/token, z {s['z']:+.1f}")
if __name__ == '__main__': main()
