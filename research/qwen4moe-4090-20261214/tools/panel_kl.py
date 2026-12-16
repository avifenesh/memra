#!/usr/bin/env python3
"""Fidelity panel for memra gate dumps. prep: panel_kl.py prep PANEL.npz IDS.bin ; score: panel_kl.py score PANEL.npz LOGITS.bin [label]
KL(reference || memra) over the reference's kept (finite) support and top-1 agreement, the fidelity_panel.py rule."""
import sys, numpy as np
mode, panel = sys.argv[1], sys.argv[2]
z = np.load(panel, allow_pickle=True); ref, pre, meta = z['ref'], z['prefix'], z['meta']
if mode == 'prep':
    parts = [np.array([len(pre)], np.uint32)]
    for p in pre: parts += [np.array([len(p)], np.uint32), np.asarray(p, np.uint32)]
    np.concatenate(parts).tofile(sys.argv[3]); print('wrote', len(pre), 'prefixes'); sys.exit()
V = ref.shape[1]; lg = np.fromfile(sys.argv[3], np.float32).reshape(-1, V); n = lg.shape[0]
kls, top = [], []
for k in range(n):
    lp = ref[k].astype(np.float64); keep = np.isfinite(lp)
    x = lg[k].astype(np.float64); lq = x - x.max(); lq -= np.log(np.exp(lq).sum())
    p = np.exp(lp[keep]); kls.append(float((p * (lp[keep] - lq[keep])).sum())); top.append(int(np.argmax(lq)) == int(meta[k][4]))
kls = np.array(kls); label = sys.argv[4] if len(sys.argv) > 4 else ''
print(f'PANEL {label}: n={n} mean KL {kls.mean():.5f} +- {kls.std(ddof=1)/np.sqrt(n):.5f} median {np.median(kls):.5f} p95 {np.percentile(kls,95):.5f} same top-1 {100*np.mean(top):.1f}%')
