#!/usr/bin/env python3
"""Dense (non-expert, non-ngram, non-vision) tensor bytes by family, layer index stripped. usage: dense_families.py <ckpt>"""
import json, struct, sys, re, collections
d = sys.argv[1].rstrip('/') + '/'
idx = json.load(open(d + 'model.safetensors.index.json'))['weight_map']
fam = collections.Counter(); cnt = collections.Counter()
for f in sorted(set(idx.values())):
    b = open(d + f, 'rb'); n = struct.unpack('<Q', b.read(8))[0]; h = json.loads(b.read(n))
    for k, v in h.items():
        if k == '__metadata__' or any(t in k for t in ('mlp.experts', 'ngram', 'visual', 'embed_tokens')) or k.startswith('mtp'): continue
        key = re.sub(r'layers\.\d+\.', 'layers.N.', k)
        fam[(key, v['dtype'])] += v['data_offsets'][1] - v['data_offsets'][0]; cnt[(key, v['dtype'])] += 1
tot = sum(fam.values())
for (k, dt), v in sorted(fam.items(), key=lambda x: -x[1])[:40]:
    print(f'{v/2**20:9.1f} MiB  x{cnt[(k,dt)]:3d}  {dt:6s} {k}')
print(f'total {tot/2**30:.3f} GiB')
