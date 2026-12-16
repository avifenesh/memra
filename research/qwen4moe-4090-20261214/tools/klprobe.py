#!/usr/bin/env python3
"""KL / top-k agreement between two probe-logit dumps (f32 [rows, vocab]). usage: klprobe.py ref.bin cand.bin rows"""
import sys, numpy as np
r=int(sys.argv[3]); a=np.fromfile(sys.argv[1],dtype=np.float32); b=np.fromfile(sys.argv[2],dtype=np.float32)
a=a[-r*(a.size//r):].reshape(r,-1) if a.size%r==0 else None; b=b.reshape(r,-1)
def ls(x): x=x-x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
la,lb=ls(a.astype(np.float64)),ls(b.astype(np.float64)); pa=np.exp(la)
kl=(pa*(la-lb)).sum(1); t1=(a.argmax(1)==b.argmax(1))
for i in range(r): print(f'row {i}: KL {kl[i]:.5f} top1 {"same" if t1[i] else "DIFF"} max|d| {np.abs(a[i]-b[i]).max():.3e}')
print(f'mean KL {kl.mean():.5f}, max {kl.max():.5f}, top1 {t1.sum()}/{r}')
