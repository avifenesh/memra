#!/usr/bin/env python3
"""VRAM budget, decode bytes/token and bandwidth roofline for Qwen4-35B-A3B (owner NVFP4 checkpoint) on RTX 4090.
Inputs: the checkpoint's safetensors headers + config.json; measured 4090 numbers (hw-4090-1214, 2026-12-14).
Usage: budget.py <ckpt_dir>"""
import json, struct, sys, collections, re
d = sys.argv[1].rstrip('/') + '/'
cfg = json.load(open(d + 'config.json'))['text_config']
idx = json.load(open(d + 'model.safetensors.index.json'))['weight_map']
T = {}
for f in sorted(set(idx.values())):
    b = open(d + f, 'rb'); n = struct.unpack('<Q', b.read(8))[0]; h = json.loads(b.read(n))
    for k, v in h.items():
        if k != '__metadata__': T[k] = (v['dtype'], v['shape'], v['data_offsets'][1] - v['data_offsets'][0])
GiB = 2**30
def cls(k):
    if 'visual' in k: return 'vision'
    if k.startswith('mtp') or '.mtp.' in k: return 'mtp'
    if 'ngram' in k: return 'ngram'
    if 'embed_tokens' in k: return 'embed'
    if 'lm_head' in k: return 'lm_head'
    if 'mlp.experts' in k: return 'experts'
    return 'dense'
B = collections.Counter(); N = collections.Counter()
for k, (dt, sh, nb) in T.items(): B[cls(k)] += nb; N[(cls(k), dt)] += nb
L = cfg['num_hidden_layers']; E = cfg['num_experts']; K = cfg['num_experts_per_tok']
print('== bytes by class (GiB)')
for c, v in sorted(B.items(), key=lambda x: -x[1]): print(f'  {c:8s} {v/GiB:7.3f}')
for (c, dt), v in sorted(N.items(), key=lambda x: -x[1]): print(f'    {c:8s} {dt:8s} {v/GiB:7.3f}')
# decode bytes per token (weights read once per token)
exp_per = B['experts'] / (L * E)                       # one routed expert, all its projections + scales
dense_layer = {k: nb for k, (dt, sh, nb) in T.items() if cls(k) == 'dense'}
# router + norms are tiny; every dense tensor is read every token (except PLE tables, gathered)
ple_tab = sum(nb for k, nb in dense_layer.items() if re.search(r'ple.*embed', k))
dense_read = B['dense'] - ple_tab
dec = {'routed experts (8/256 x 40)': exp_per * K * L, 'dense trunk (BF16)': dense_read, 'lm_head (BF16)': B['lm_head']}
print('== decode bytes / token')
for k, v in dec.items(): print(f'  {k:28s} {v/1e9:6.3f} GB')
tot = sum(dec.values())
BW = 959e9  # measured 4090 DRAM read, >=96 MB working set
print(f'  total {tot/1e9:.3f} GB -> roofline {tot/BW*1e3:.2f} ms/token = {BW/tot:.0f} tok/s at {BW/1e9:.0f} GB/s')
for name, f in [('lm_head int8', B['lm_head']/2), ('dense+head int8', (dense_read + B['lm_head'])/2)]:
    t2 = tot - ( (B['lm_head'] - f) if name=='lm_head int8' else (dense_read + B['lm_head'] - f) )
    print(f'  what-if {name:16s}: {t2/1e9:.3f} GB -> {BW/t2:.0f} tok/s')
# VRAM
usable = 24132 * 2**20     # nvidia-smi free after driver reservation
ctx = 450 * 2**20          # assumed CUDA context + module images (to be measured on the box)
res = B['experts'] + dense_read + B['lm_head'] + B['mtp']
print('== VRAM (GiB)')
print(f'  usable {usable/GiB:.2f}; resident weights (experts+dense+head+mtp) {res/GiB:.2f}; context est {ctx/GiB:.2f}; left {(usable-res-ctx)/GiB:.2f}')
# per-session state
fa = cfg['layer_types'].count('full_attention'); la = cfg['layer_types'].count('linear_attention')
kv_tok = fa * cfg['num_key_value_heads'] * cfg['head_dim'] * 2 * 1          # K+V, 8-bit
idx_tok = fa * cfg['indexer_kv_heads'] * cfg['indexer_head_dim'] / cfg['indexer_compress_ratio'] * 1  # 8-bit compressed indexer keys (assumed)
gdn = la * cfg['linear_num_value_heads'] * cfg['linear_key_head_dim'] * cfg['linear_value_head_dim'] * 4
conv = la * (2*cfg['linear_num_key_heads']*cfg['linear_key_head_dim'] + cfg['linear_num_value_heads']*cfg['linear_value_head_dim']) * (cfg['linear_conv_kernel_dim']-1) * 4
print(f'== per session: KV8 {kv_tok} B/token (+indexer ~{idx_tok:.0f}); GDN state {gdn/2**20:.1f} MiB + conv {conv/2**20:.2f} MiB')
for ctxlen in (8192, 32768, 131072):
    s = kv_tok*ctxlen + idx_tok*ctxlen + gdn + conv
    print(f'  {ctxlen:7d} tokens: {s/GiB:.3f} GiB/session, x2 {2*s/GiB:.3f}')
print(f'== n-gram table: {B["ngram"]/GiB:.2f} GiB as stored; host RAM 24 GB box')
