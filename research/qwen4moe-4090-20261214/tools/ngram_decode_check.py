#!/usr/bin/env python3
"""Decode check: NVFP4 (Flare) n-gram rows vs the FP8 checkpoint's rows, both nibble orders.
usage: ngram_decode_check.py <fp8_ckpt_dir> <flare_dir> [n_rows=2000]"""
import json, struct, sys, numpy as np
def tensors(d):
    idx = json.load(open(d + '/model.safetensors.index.json'))['weight_map']; out = {}
    for name, f in idx.items():
        if 'ngram_embedding' in name: out[name] = d + '/' + f
    return out
def read(path, name):
    with open(path, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]; h = json.loads(fh.read(n)); v = h[name]
        fh.seek(8 + n + v['data_offsets'][0]); b = fh.read(v['data_offsets'][1] - v['data_offsets'][0])
    return v['dtype'], v['shape'], b
def e4m3(x):
    x = x.astype(np.int32); s = np.where(x & 0x80, -1.0, 1.0); e = (x >> 3) & 15; m = x & 7
    v = np.where(e == 0, m / 8.0 * 2.0**-6, (1 + m / 8.0) * 2.0**(e - 7.0)); v = np.where((x & 0x7f) == 0x7f, np.nan, v); return s * v
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)
fp8d, nvd = sys.argv[1], sys.argv[2]; nrows = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
A, Bn = tensors(fp8d), tensors(nvd)
stem = [k for k in A if k.endswith('shard_0.weight')][0].rsplit('.shard_0.weight', 1)[0]
dt, sh, fb = read(A[stem + '.shard_0.weight'], stem + '.shard_0.weight')
_, _, sb = read(A[stem + '.weight_scale'] if stem + '.weight_scale' in A else A[[k for k in A if k.endswith('weight_scale') and 'shard' not in k][0]], [k for k in A if k.endswith('weight_scale') and 'shard' not in k][0] if stem + '.weight_scale' not in A else stem + '.weight_scale')
fscale = struct.unpack('<f', sb[:4])[0]
D = sh[1]; rows = np.random.default_rng(0).choice(sh[0], nrows, replace=False)
ref = e4m3(np.frombuffer(fb, np.uint8).reshape(sh)[rows]) * fscale
_, csh, cb = read(Bn[stem + '.shard_0.weight'], stem + '.shard_0.weight')
_, ssh, scb = read(Bn[stem + '.shard_0.weight_scale'], stem + '.shard_0.weight_scale')
_, _, s2b = read(Bn[stem + '.weight_scale_2'], stem + '.weight_scale_2'); s2 = struct.unpack('<f', s2b)[0]
codes = np.frombuffer(cb, np.uint8).reshape(csh)[rows]; scales = e4m3(np.frombuffer(scb, np.uint8).reshape(ssh)[rows])
print(f'fp8 dtype {dt} shape {sh} tensor scale {fscale:.3e}; nvfp4 codes {csh} scales {ssh} scale2 {s2:.3e}')
for order in ('low-first', 'high-first'):
    lo, hi = codes & 15, codes >> 4
    q = np.stack([lo, hi] if order == 'low-first' else [hi, lo], -1).reshape(len(rows), D)
    val = E2M1[q] * np.repeat(scales, 16, axis=1) * s2
    err = val - ref; rel = np.linalg.norm(err) / np.linalg.norm(ref)
    cos = np.sum(val * ref) / np.linalg.norm(val) / np.linalg.norm(ref)
    print(f'{order:10s}: rel L2 err {rel:.4f}  cosine {cos:.5f}  mean|ref| {np.abs(ref).mean():.3e} mean|val| {np.abs(val).mean():.3e}')
