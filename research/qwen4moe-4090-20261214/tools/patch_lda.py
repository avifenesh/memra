#!/usr/bin/env python3
"""Patch flash_attn.cu's ld_A address conversion to an explicit runtime cvta.to.shared. usage: patch_lda.py <src> <dst>"""
import sys
s=open(sys.argv[1]).read()
old='''    const uint32_t* xs = (const uint32_t*)xs0 + (threadIdx.x % 16)*stride_pairs + (threadIdx.x / 16)*4;
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(xs);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];"'''
new='''    const uint32_t* xs = (const uint32_t*)xs0 + (threadIdx.x % 16)*stride_pairs + (threadIdx.x / 16)*4;
    uint32_t addr;
    asm volatile("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(addr) : "l"(xs));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];"'''
assert s.count(old)==1, s.count(old); open(sys.argv[2],'w').write(s.replace(old,new)); print('patched')
