#!/usr/bin/env python3
"""Per-kernel SASS comparison of a cu/ source variant against the committed source, per arch.
usage: sasscmp.py <engine_dir> <variant.cu> <tu: kernels.cu> [arch ...]   (arch: 120a, 89)
Prints, per arch, the kernels whose normalized SASS differs, plus FFMA/FMUL/FADD counts for named kernels."""
import subprocess, sys, re, os, tempfile, collections
eng, var, tu = sys.argv[1], sys.argv[2], sys.argv[3]
archs = sys.argv[4:] or ['120a', '89']
FLAGS = {'120a': [], '89': ['-DMEMRA_PORTABLE_CUDA=1', '-DMEMRA_ADA_MMA=1'], '90a': ['-DMEMRA_PORTABLE_CUDA=1', '-DMEMRA_HOPPER_MMA=1']}
def sass(src, arch, tag):
    out = f'/tmp/sasscmp_{tag}_{arch}.cubin'
    if not (os.path.exists(out) and tag == 'base' and os.path.getmtime(out) > os.path.getmtime(src)):
        subprocess.run(['nvcc', '-gencode', f'arch=compute_{arch},code=sm_{arch}', '-O3', '-cubin', *FLAGS[arch], '-I', os.path.join(eng, 'cu'), '-o', out, src], check=True, cwd=eng)
    txt = subprocess.run(['cuobjdump', '-sass', out], capture_output=True, text=True, check=True).stdout
    funcs = {}; cur = None
    for l in txt.splitlines():
        m = re.match(r'\s+Function : (\S+)', l)
        if m: cur = m.group(1); funcs[cur] = []; continue
        if cur:
            m = re.match(r'\s+/\*[0-9a-f]{4,}\*/\s+(.*?);', l)
            if m: funcs[cur].append(re.sub(r'\s+', ' ', m.group(1)))
    return funcs
base_src = os.path.join(eng, 'cu', tu)
for arch in archs:
    b = sass(base_src, arch, 'base'); v = sass(var, arch, 'var')
    diff = sorted(k for k in set(b) | set(v) if b.get(k) != v.get(k))
    print(f'== {arch}: {len(b)} kernels, {len(diff)} changed')
    for k in diff:
        cb = collections.Counter(x.split()[0] for x in b.get(k, [])); cv = collections.Counter(x.split()[0] for x in v.get(k, []))
        print(f'  {k[:90]}: FFMA {cb["FFMA"]}->{cv["FFMA"]} FMUL {cb["FMUL"]}->{cv["FMUL"]} FADD {cb["FADD"]}->{cv["FADD"]} len {len(b.get(k,[]))}->{len(v.get(k,[]))}')
