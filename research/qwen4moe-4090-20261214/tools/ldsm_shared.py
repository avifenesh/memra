#!/usr/bin/env python3
"""Give the shared state space to every ldmatrix that is handed a 32-bit shared address ("r" operand).
Without it PTX treats the operand as GENERIC, which only works where the generic shared window's low 32 bits are zero.
usage: ldsm_shared.py <cu_dir>   (prints each site changed)"""
import re, sys, os, glob
root = sys.argv[1]; total = 0
for f in sorted(glob.glob(os.path.join(root, '*.cu')) + glob.glob(os.path.join(root, '*.cuh')) + glob.glob(os.path.join(root, '*.inc'))):
    lines = open(f).read().split('\n'); ch = 0
    for i, l in enumerate(lines):
        m = re.search(r'(ldmatrix\.sync\.aligned\.m8n8\.x[124](?:\.trans)?)(\.b16)', l)
        if not m or '.shared' in l: continue
        ctx = ' '.join(lines[i:i+3])
        if '"r"(' not in ctx.split(m.group(0))[1]: continue      # generic 64-bit pointer: leave
        lines[i] = l.replace(m.group(0), m.group(1) + '.shared' + m.group(2), 1); ch += 1
        print(f'{os.path.basename(f)}:{i+1}: {m.group(0)} -> {m.group(1)}.shared{m.group(2)}')
    if ch: open(f, 'w').write('\n'.join(lines)); total += ch
print('sites changed', total)
