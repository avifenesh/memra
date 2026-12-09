"""NVFP4 post-training weight quantization (fake-quant + export).

Layout (NVIDIA NVFP4, as used by ModelOpt/TensorRT-LLM checkpoints):
  * element: FP4 E2M1 (sign, 2-bit exponent, 1-bit mantissa) -> magnitudes
    {0, .5, 1, 1.5, 2, 3, 4, 6}; 4-bit code = sign<<3 | magnitude index
    (the index equals the E2M1 bit pattern eem).
  * one FP8 E4M3 scale per 16 consecutive input (last-dim) elements of a row.
  * one FP32 per-tensor scale: global = amax(|W|) / (6 * 448).
  W ~= e2m1(code) * float(fp8_scale[row, col // 16]) * global
Rounding: round-to-nearest, ties to even code; values beyond 6 saturate.
Export: <name>.weight uint8 [out, in_pad/2] (two codes per byte, low nibble =
even column), <name>.weight_scale float8_e4m3fn [out, in_pad/16] (row-major,
not swizzled), <name>.weight_scale_2 float32 [1]. in_pad = in rounded up to 16,
zero padded.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK = 16
FP4_MAX, FP8_MAX = 6.0, 448.0
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def round_e2m1(a):
    """a >= 0 (float) -> magnitude index 0..7, nearest, ties to even index."""
    mids = _MIDS.to(a.device, a.dtype)
    idx = torch.bucketize(a.clamp(max=FP4_MAX), mids)              # a == mid -> lower index
    tie = (idx < 7) & (a == mids[idx.clamp(max=6)])
    return idx + (tie & (idx % 2 == 1)).long()


def quantize(w):
    """w [..., in] -> dict(codes uint8 [..., in_pad], scale fp8 [..., in_pad/16], global fp32 scalar, n=in)."""
    w = w.detach().float()
    n = w.shape[-1]
    pad = (-n) % BLOCK
    if pad:
        w = F.pad(w, (0, pad))
    wb = w.reshape(*w.shape[:-1], -1, BLOCK)
    amax = w.abs().max()
    g = (amax / (FP4_MAX * FP8_MAX)) if amax > 0 else w.new_tensor(1.0)
    s = (wb.abs().amax(-1) / FP4_MAX / g).clamp(max=FP8_MAX).to(torch.float8_e4m3fn)
    sf = s.float()[..., None] * g
    x = torch.where(sf > 0, wb / torch.where(sf > 0, sf, torch.ones_like(sf)), torch.zeros_like(wb))
    mag = round_e2m1(x.abs())
    codes = (mag + 8 * ((x < 0) & (mag > 0)).long()).to(torch.uint8).reshape(w.shape)
    return {"codes": codes, "scale": s, "global": g.float().reshape(1), "n": n}


def dequantize(q, dtype=torch.float32):
    c = q["codes"].long()
    v = E2M1.to(c.device)[c & 7] * (1 - 2 * (c >> 3)).float()
    v = v.reshape(*c.shape[:-1], -1, BLOCK) * q["scale"].float()[..., None] * q["global"].float()
    return v.reshape(c.shape)[..., : q["n"]].to(dtype)


def fake_quant(w):
    return dequantize(quantize(w), w.dtype)


def pack(codes):
    assert codes.shape[-1] % 2 == 0
    return (codes[..., 0::2] & 0xF) | (codes[..., 1::2] << 4)


def unpack(packed):
    return torch.stack([packed & 0xF, packed >> 4], -1).flatten(-2)


def quant_targets(model):
    """All nn.Linear modules of the drafter (includes W_z and W_base)."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]


@torch.no_grad()
def fake_quantize_model(model):
    """In-place: replace every Linear weight by its NVFP4 dequantized value. Returns error stats."""
    stats = {}
    for name, m in quant_targets(model):
        w = m.weight.data
        dq = fake_quant(w.float())
        err = (dq - w.float()).pow(2).mean().sqrt() / w.float().pow(2).mean().sqrt().clamp(min=1e-30)
        stats[name] = err.item()
        m.weight.data.copy_(dq.to(w.dtype))
    return stats


@torch.no_grad()
def export(model, path, extra_meta=None):
    """Write the NVFP4 checkpoint + <path>.json layout description."""
    from safetensors.torch import save_file
    tensors, layout = {}, {}
    qnames = set()
    for name, m in quant_targets(model):
        q = quantize(m.weight)
        tensors[f"{name}.weight"] = pack(q["codes"]).contiguous()
        tensors[f"{name}.weight_scale"] = q["scale"].contiguous()
        tensors[f"{name}.weight_scale_2"] = q["global"].contiguous()
        layout[name] = {"shape": list(m.weight.shape), "in_padded": q["codes"].shape[-1]}
        qnames.add(f"{name}.weight")
    for k, v in model.state_dict().items():
        if k in qnames:
            continue
        tensors[k] = v.contiguous() if not v.is_floating_point() else v.to(torch.bfloat16).contiguous()
    meta = {
        "format": "nvfp4", "block_size": BLOCK, "element": "e2m1, code = sign<<3 | idx, idx -> [0,.5,1,1.5,2,3,4,6]",
        "packing": "uint8, two codes per byte, low nibble = even input column",
        "block_scale": "float8_e4m3fn per 16 input elements, row-major [out, in_padded/16], not swizzled",
        "global_scale": "float32 weight_scale_2 = amax/(6*448); W = e2m1 * block_scale * weight_scale_2",
        "rounding": "nearest, ties to even, saturate at 6", "quantized": layout,
        "unquantized": "remaining floating tensors bf16; d2t/t2d int64 (draft id -> target id)",
    }
    if extra_meta:
        meta.update(extra_meta)
    save_file(tensors, path, metadata={"nvfp4_layout": json.dumps(meta)})
    with open(path + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def load_export(path, dtype=torch.float32):
    """Read an export back into a dequantized state_dict (for checks / reference runtimes)."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        meta = json.loads(f.metadata()["nvfp4_layout"])
        t = {k: f.get_tensor(k) for k in f.keys()}
    sd = {}
    for name, info in meta["quantized"].items():
        q = {"codes": unpack(t.pop(f"{name}.weight")), "scale": t.pop(f"{name}.weight_scale"),
             "global": t.pop(f"{name}.weight_scale_2"), "n": info["shape"][-1]}
        sd[f"{name}.weight"] = dequantize(q, dtype)
    sd.update({k: (v.to(dtype) if v.is_floating_point() else v) for k, v in t.items()})
    return sd, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="export a trained drafter checkpoint to NVFP4")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from model import DrafterConfig, build_model
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = DrafterConfig.from_dict(ck["config"])
    m = build_model(cfg)
    m.load_state_dict(ck["model"])
    meta = export(m, a.out, {"config": cfg.to_dict()})
    print(json.dumps({"out": a.out, "quantized_tensors": len(meta["quantized"])}))


if __name__ == "__main__":
    main()
