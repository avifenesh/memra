#!/usr/bin/env python3
"""Expert sharing in qwen4_moe routes (MEMRA_MOE_WEIGHT_TRACE lines: <layer> <t> <e:w,...>,
token-major, `selected` picks per token). Prefill lines have t > 1, decode lines t == 1
(decode needs MEMRA_Q4E_ROUTER_AUDIT=1 to be traced on the single-card route).

Usage: expert-sharing.py <trace> [selected=8] [experts=256]
"""
import sys, collections, statistics as st

path = sys.argv[1]
sel = int(sys.argv[2]) if len(sys.argv) > 2 else 8
E = int(sys.argv[3]) if len(sys.argv) > 3 else 256
prefill = collections.defaultdict(list)   # layer -> list of per-chunk Counter
decode = collections.defaultdict(list)    # layer -> list of per-step expert sets
for line in open(path):
    parts = line.split()
    if len(parts) < 3:
        continue
    layer, t = int(parts[0]), int(parts[1])
    ids = [int(x.split(':')[0]) for x in parts[2].split(',')]
    if t > 1:
        prefill[layer].append((t, collections.Counter(ids)))
    else:
        decode[layer].append(set(ids))

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]

print("== prefill sharing per layer (all chunks pooled per layer)")
print("layer chunks tokens slots distinct hit% slots/expert p50 max top16% top32% cold(<=2tok)%")
agg = []
for layer in sorted(prefill):
    tot = collections.Counter(); toks = 0
    for t, c in prefill[layer]:
        tot.update(c); toks += t
    counts = sorted(tot.values(), reverse=True)
    slots = sum(counts); distinct = len(counts)
    top16 = sum(counts[:16]) / slots; top32 = sum(counts[:32]) / slots
    cold = sum(1 for v in counts if v <= 2) / E
    agg.append((distinct, slots / distinct, top16, top32))
    print(f"{layer:5d} {len(prefill[layer]):6d} {toks:6d} {slots:6d} {distinct:8d} {100*distinct/E:5.1f} "
          f"{slots/distinct:12.1f} {pct(counts,0.5):4d} {counts[0]:4d} {100*top16:6.1f} {100*top32:6.1f} {100*cold:6.1f}")
if agg:
    print(f"mean distinct {st.mean(a[0] for a in agg):.1f}/{E}, mean slots/expert {st.mean(a[1] for a in agg):.1f}, "
          f"mean top16 {100*st.mean(a[2] for a in agg):.1f}%, top32 {100*st.mean(a[3] for a in agg):.1f}%")

print()
print("== decode locality per layer")
print("layer steps reuse_prev% ws16 ws64 hot64_cov% hot128_cov% hot192_cov% (hot = top-N from this layer's prefill)")
cov_all = collections.defaultdict(list)
for layer in sorted(decode):
    steps = decode[layer]
    if len(steps) < 2:
        continue
    reuse = [len(steps[i] & steps[i-1]) / sel for i in range(1, len(steps))]
    def ws(w):
        return st.mean(len(set().union(*steps[i:i+w])) for i in range(0, max(1, len(steps) - w + 1)))
    pre = collections.Counter()
    for t, c in prefill.get(layer, []):
        pre.update(c)
    ranked = [e for e, _ in pre.most_common()]
    covs = []
    for n in (64, 128, 192):
        hot = set(ranked[:n])
        cov = sum(len(s & hot) for s in steps) / (sel * len(steps)) if hot else float('nan')
        covs.append(cov); cov_all[n].append(cov)
    print(f"{layer:5d} {len(steps):5d} {100*st.mean(reuse):10.1f} {ws(16):5.1f} {ws(64):5.1f} "
          + " ".join(f"{100*c:9.1f}" for c in covs))
for n, v in cov_all.items():
    if v:
        print(f"mean decode coverage by prefill-hot top-{n}: {100*st.mean(v):.1f}%")
