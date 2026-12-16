#!/usr/bin/env python3
"""Make kernels.cu variants that spell out the NVFP4 sel-matvec rounding. usage: variant.py <src> <dst> <mode>
mode A: acc += fma(s_lo, d0, s_hi*d1)   mode B: acc += fma(s_hi, d1, s_lo*d0)   + 'D' suffix: q4e_dot8 as explicit fma chain"""
import re, sys
src, dst, mode = sys.argv[1:4]
s = open(src).read()
pat = re.compile(r'(\b(?:acc\d|acc\[r\])) \+= (q4e_ue4m3\([^;]*?\)) \* (d\w+)\s*\+ (q4e_ue4m3\([^;]*?\)) \* (d\w+);', re.S)
def rep(m):
    a, s0, d0, s1, d1 = m.groups()
    if mode[0] == 'A': e = f'__fmaf_rn({s0}, {d0}, __fmul_rn({s1}, {d1}))'
    else: e = f'__fmaf_rn({s1}, {d1}, __fmul_rn({s0}, {d0}))'
    return f'{a} = __fadd_rn({a}, {e});'
s, n = pat.subn(rep, s)
if 'D' in mode:
    s = s.replace('    float d = 0.0f;\n    d += lut[u & 15] * a.x;', '    float d = __fmul_rn(lut[u & 15], a.x);')
    s = re.sub(r'    d \+= (lut\[\(u >> \d+\) & 15\]) \* (\w\.\w);', r'    d = __fmaf_rn(\1, \2, d);', s)
open(dst, 'w').write(s); print('combine sites', n)
