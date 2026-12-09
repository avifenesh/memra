#!/usr/bin/env python3
"""Cross-layer prediction: experts routed at layer s-1 for this token -> likely experts at layer s (from prompt co-occurrence)."""
import json, collections, sys
fixed = [set(x) for x in json.load(open("/data/workspace/bench/policy_r70.json"))["device_resident_ids"]]
for name in sys.argv[1:]:
    d = json.load(open(f"/data/workspace/bench/trace_{name}.json"))
    P, toks, trace = d["prompt_ids"], d["tokens"], d["trace"]
    pre = {s: ids for s, ids in trace if len(ids) > 8}
    dec = [(s, ids) for s, ids in trace if len(ids) == 8]
    slots = sorted({s for s, _ in dec}); nslot = len(slots); steps = len(dec) // nslot
    rows = len(pre[slots[0]]) // 8
    co = {s: collections.defaultdict(collections.Counter) for s in slots}
    for i in range(1, nslot):
        a, b = pre[slots[i - 1]], pre[slots[i]]
        for r in range(rows):
            nxt = [e for e in b[r * 8:(r + 1) * 8] if e not in fixed[slots[i] % 48]]
            for e in a[r * 8:(r + 1) * 8]:
                for n in nxt: co[slots[i]][e][n] += 1
    out = {}
    for K in (2, 4, 8, 12):
        mh = mt = 0
        for j in range(steps):
            for i in range(1, nslot):
                prev = dec[j * nslot + i - 1][1]; s, ids = dec[j * nslot + i]
                score = collections.Counter()
                for e in prev: score.update(co[s][e])
                cand = [e for e, _ in score.most_common(K)]
                miss = [e for e in ids if e not in fixed[s % 48]]
                mh += sum(e in cand for e in miss); mt += len(miss)
        out[K] = round(mh / max(mt, 1), 3)
    print(name, "cross-layer recall of non-static picks at K per layer:", out, flush=True)
