#!/usr/bin/env python3
"""Compare dumps from selg_bits2 (v3 block then g block, f32). usage: cmpdump.py a.bin b.bin"""
import sys, numpy as np
a=np.fromfile(sys.argv[1],dtype=np.uint32); b=np.fromfile(sys.argv[2],dtype=np.uint32); n=a.size//2
print(f'{sys.argv[1]} vs {sys.argv[2]}: v3 mismatches {int((a[:n]!=b[:n]).sum())}, g mismatches {int((a[n:]!=b[n:]).sum())} of {n}')
