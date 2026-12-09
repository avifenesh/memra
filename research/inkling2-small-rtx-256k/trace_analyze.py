#!/usr/bin/env python3
"""How well does the input token's identity predict its decode routing? Table from the session's own prefill."""
import json, collections, sys
fixed = [set(x) for x in json.load(open("/data/workspace/bench/policy_r70.json"))["device_resident_ids"]]
for name in sys.argv[1:]:
    d = json.load(open(f"/data/workspace/bench/trace_{name}.json"))
    P, toks, trace = d["prompt_ids"], d["tokens"], d["trace"]
    pre = [(s, ids) for s, ids in trace if len(ids) > 8]
    dec = [(s, ids) for s, ids in trace if len(ids) == 8]
    slots = sorted({s for s, _ in dec})
    # prefill: row r of each call -> token P[offset + r]; calls are per chunk and per slot in order
    table = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    layer_freq = collections.defaultdict(collections.Counter)
    off = {s: 0 for s in slots}
    for s, ids in pre:
        rows = len(ids) // 8
        for r in range(rows):
            tok = P[off[s] + r]
            for e in ids[r * 8:(r + 1) * 8]:
                table[tok][s][e] += 1; layer_freq[s][e] += 1
        off[s] += rows
    nslot = len(slots)
    steps = len(dec) // nslot
    res = {}
    for K in (8, 16, 24, 32):
        hit = tot = hit_f = mh = mt = 0
        for j in range(steps):
            tok = toks[j]
            for i in range(nslot):
                s, ids = dec[j * nslot + i]
                cand = [e for e, _ in table[tok][s].most_common(K)]
                if len(cand) < K:  # fill from the session's layer frequency
                    for e, _ in layer_freq[s].most_common(K * 2):
                        if e not in cand: cand.append(e)
                        if len(cand) >= K: break
                freq = [e for e, _ in layer_freq[s].most_common(K)]
                hit += sum(e in cand for e in ids); hit_f += sum(e in freq for e in ids); tot += len(ids)
                miss = [e for e in ids if e not in fixed[s % 48]]
                cm = [e for e in cand if e not in fixed[s % 48]]
                mh += sum(e in cm for e in miss); mt += len(miss)
        res[K] = (round(hit / tot, 3), round(hit_f / tot, 3), "nonstatic recall", round(mh / max(mt, 1), 3), "nonstatic per step", round(mt / steps, 1))
    seen = sum(1 for j in range(steps) if toks[j] in table)
    print(name, f"steps={steps} slots={nslot} decode tokens seen in prompt={seen}/{steps}", "K: (token-table recall, session-frequency recall)", res, flush=True)

print("--- budget spent only on non-static experts ---")
for name in sys.argv[1:]:
    d = json.load(open(f"/data/workspace/bench/trace_{name}.json"))
    P, toks, trace = d["prompt_ids"], d["tokens"], d["trace"]
    pre = [(s, ids) for s, ids in trace if len(ids) > 8]; dec = [(s, ids) for s, ids in trace if len(ids) == 8]
    slots = sorted({s for s, _ in dec}); nslot = len(slots); steps = len(dec) // nslot
    table = collections.defaultdict(lambda: collections.defaultdict(collections.Counter)); lf = collections.defaultdict(collections.Counter)
    off = {s: 0 for s in slots}
    for s, ids in pre:
        rows = len(ids) // 8
        for r in range(rows):
            tok = P[off[s] + r]
            for e in ids[r * 8:(r + 1) * 8]:
                if e not in fixed[s % 48]: table[tok][s][e] += 1; lf[s][e] += 1
        off[s] += rows
    out = {}
    for K in (2, 4, 8):
        mh = mt = 0
        for j in range(steps):
            tok = toks[j]
            for i in range(nslot):
                s, ids = dec[j * nslot + i]
                cand = [e for e, _ in table[tok][s].most_common(K)]
                for e, _ in lf[s].most_common(K * 3):
                    if len(cand) >= K: break
                    if e not in cand: cand.append(e)
                miss = [e for e in ids if e not in fixed[s % 48]]
                mh += sum(e in cand for e in miss); mt += len(miss)
        out[K] = round(mh / max(mt, 1), 3)
    print(name, "misses/step", round(mt / steps, 1), "recall of misses at K per layer:", out, flush=True)
