#!/usr/bin/env python3
"""Placement policy: static VRAM = hottest non-tmpfs experts; small dynamic slots; pin priority for the rest.
usage: mkpolicy2.py BUDGET_MIB SLOTS_PER_LAYER OUT_POLICY OUT_PRIORITY [MODEL_DIR] [SHM_SLOT_BONUS]"""
import json, struct, glob, os, re, sys
budget = float(sys.argv[1]) * 1048576; slots = int(sys.argv[2]); outp, outq = sys.argv[3], sys.argv[4]
M = sys.argv[5] if len(sys.argv) > 5 else '/data/models/mel-3.17bpw'
size = [[0]*384 for _ in range(48)]; shm = [[True]*384 for _ in range(48)]
for f in sorted(glob.glob(M + '/model-*.safetensors')):
    if 'dense' in f: continue
    real = os.path.realpath(f); on_shm = '/blobs/' in real
    with open(f, 'rb') as h:
        L = struct.unpack('<Q', h.read(8))[0]; hd = json.loads(h.read(L))
    for k, v in hd.items():
        m = re.match(r'model\.llm\.layers\.(\d+)\.mlp\.experts\.(\d+)\.', k)
        if not m: continue
        l, e = int(m.group(1)), int(m.group(2))
        size[l][e] += v['data_offsets'][1] - v['data_offsets'][0]
        if not on_shm: shm[l][e] = False
hints = json.load(open('/data/workspace/bench/decode-transition-hints.json'))
freq = [[sum(x >> 16 for x in hints['layers'][l][e]) + 1e-3 for e in range(384)] for l in range(48)]
if os.environ.get('COUNTS'):
    cnt = json.load(open(os.environ['COUNTS']))['counts']
    # real routing counts dominate; the hint proxy only breaks ties
    tot = sum(map(sum, cnt)) or 1; htot = sum(map(sum, freq))
    freq = [[cnt[l][e] / tot + 1e-3 * freq[l][e] / htot for e in range(384)] for l in range(48)]
slot_bytes = max(max(r) for r in size)
shared = 1.2e9
fixed_budget = budget - shared - slots * 48 * slot_bytes
cand = sorted(((freq[l][e], l, e) for l in range(48) for e in range(384) if not shm[l][e]), reverse=True)
fixed = [[] for _ in range(48)]; used = 0
for f, l, e in cand:
    if used + size[l][e] > fixed_budget: continue
    fixed[l].append(e); used += size[l][e]
for l in range(48):
    if not fixed[l]: fixed[l].append(max(range(384), key=lambda e: freq[l][e]))
fixed = [sorted(x) for x in fixed]
nf = sum(len(x) for x in fixed)
json.dump({"device_resident_ids": fixed, "decode_cache_slots": [slots]*48, "decode_transition_hints": hints}, open(outp, 'w'))
fs = [set(x) for x in fixed]
prio = [[(-1.0 if e in fs[l] else freq[l][e]) for e in range(384)] for l in range(48)]
json.dump({"counts": prio}, open(outq, 'w'))
tot = sum(map(sum, size)); shm_b = sum(size[l][e] for l in range(48) for e in range(384) if shm[l][e])
print(f"experts {tot/1e9:.2f} GB, tmpfs {shm_b/1e9:.2f} GB, fixed {nf} = {used/1e9:.2f} GB, slots {slots*48} x {slot_bytes/1e6:.1f} MB")
print(f"disk experts not fixed: {(tot-shm_b-used)/1e9:.2f} GB  (pin budget must cover this; remainder is the 9p tail)")
mass = sum(freq[l][e] for l in range(48) for e in fs[l]) / sum(map(sum, freq))
shm_mass = sum(freq[l][e] for l in range(48) for e in range(384) if shm[l][e]) / sum(map(sum, freq))
print(f"routing mass: static VRAM {mass:.3f}, tmpfs {shm_mass:.3f}")
