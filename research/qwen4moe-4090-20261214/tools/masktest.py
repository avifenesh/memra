#!/usr/bin/env python3
"""Standalone launch of fa_prefill_bf16kv_pp_mask(_h2) from a memra fatbin (cuda-bindings driver API).
usage: masktest.py <flash_attn.fatbin> <kernel> <T> <T_kv> <smem_bytes> [warps]"""
import sys, numpy as np, torch
from cuda.bindings import driver as cu
def ck(r):
    err = r[0] if isinstance(r, tuple) else r
    if err != cu.CUresult.CUDA_SUCCESS: raise RuntimeError(cu.cuGetErrorName(err)[1].decode())
    return r[1:] if isinstance(r, tuple) and len(r) > 2 else (r[1] if isinstance(r, tuple) and len(r) == 2 else None)
fat, kname, T, Tkv, smem = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
h2 = kname.endswith('_h2'); warps = 8 if h2 else 4
torch.cuda.init(); torch.zeros(1, device='cuda'); torch.manual_seed(1234)
mod = ck(cu.cuModuleLoadData(open(fat,'rb').read()))
fn = ck(cu.cuModuleGetFunction(mod, kname.encode()))
ck(cu.cuFuncSetAttribute(fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
print('maxdyn attr', ck(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn)),
      'static', ck(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn)),
      'regs', ck(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fn)))
H, Hkv, D = 16, 2, 256
q = torch.randn(T*H*D, device='cuda'); kb = torch.randn(Tkv*Hkv*D, device='cuda').bfloat16(); vb = torch.randn(Tkv*Hkv*D, device='cuda').bfloat16()
o = torch.zeros(T*H*D, device='cuda'); kw = (Tkv+31)//32
keep = torch.full((T*kw,), -1, dtype=torch.int32, device='cuda')
import ctypes
args = [ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(kb.data_ptr()), ctypes.c_void_p(vb.data_ptr()), ctypes.c_void_p(o.data_ptr()),
        ctypes.c_int(D), ctypes.c_int(H), ctypes.c_int(Hkv), ctypes.c_int(T), ctypes.c_int(Tkv), ctypes.c_float(D**-0.5), ctypes.c_int(1),
        ctypes.c_void_p(keep.data_ptr()), ctypes.c_int(kw)]
ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
hpb = 2 if h2 else 1
ck(cu.cuLaunchKernel(fn, (T+63)//64, H//hpb, 1, 32, warps, 1, smem, 0, ctypes.addressof(ptrs), 0))
r = cu.cuCtxSynchronize()[0]
if len(sys.argv) > 6 and r == cu.CUresult.CUDA_SUCCESS: o.cpu().numpy().tofile(sys.argv[6])
print(kname, 'T', T, 'Tkv', Tkv, 'smem', smem, '->', cu.cuGetErrorName(r)[1].decode(), 'out finite', bool(torch.isfinite(o).all()) if r == cu.CUresult.CUDA_SUCCESS else '-')
