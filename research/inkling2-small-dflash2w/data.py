"""Training data for the DFlash2-W drafter.

Shard format (one safetensors file per shard, rows = token positions in order):
  taps       uint8 (fp8 e4m3 bits) [N, T, Ht] + tap_scale float32 [N, T]  (T = 4 or 8 taps)
             (value = fp8 * tap_scale, tap_scale = row/tap absmax / 448), or bf16 [N, n_taps, Ht]
  ids        int32 [N]  input token at each position
  next       int32 [N]  target greedy next token after position i
  doc        int32 [N]  document id; documents are contiguous runs
  topk_ids   int32 [N, k], topk_p float16 [N, k]   optional soft targets (target top-k)

Optional safetensors metadata "tap_layers" ("5,11,...") names the target layer of each tap slot.
The model picks its taps out of the T slots (resolve_tap_layout): explicit --taps-layout, else by
layer id from the metadata, else identity when T matches, else the DSpark 8-tap order
[5,11,17,23,29,35,41,48] (so a 4-tap [5,23,41,48] model reads slots [0,3,6,7] of an 8-tap shard).

A training sample is a segment of seg_len consecutive rows plus up to A anchors p
inside it. Block of anchor p = [ids[p], mask * (K-1)], labels[k-1] = next[p+k-1]
for slots k = 1..K-1, context = rows j in [p - ctx_window, p) of the same document
(the whole context window must lie inside the segment). Blocks never cross documents.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.data import IterableDataset, get_worker_info

FP8_MAX = 448.0
DSPARK_TAP_LAYERS = [5, 11, 17, 23, 29, 35, 41, 48]   # gen_taps plan tap indices 0..7


def resolve_tap_layout(shard_taps, shard_layers, model_layers, explicit=None):
    """Shard tap slots the model reads, in model tap order, or None for identity."""
    n = len(model_layers)
    if explicit is not None:
        sel = [int(i) for i in (explicit.split(",") if isinstance(explicit, str) else explicit)]
        if len(sel) != n or not all(0 <= i < shard_taps for i in sel):
            raise ValueError(f"--taps-layout {sel}: need {n} slots in [0, {shard_taps})")
    elif shard_layers:
        missing = [l for l in model_layers if l not in shard_layers]
        if missing:
            raise ValueError(f"shard taps are layers {shard_layers}; model wants {model_layers}")
        sel = [shard_layers.index(l) for l in model_layers]
    elif shard_taps == n:
        sel = list(range(n))
    elif shard_taps == len(DSPARK_TAP_LAYERS) and all(l in DSPARK_TAP_LAYERS for l in model_layers):
        sel = [DSPARK_TAP_LAYERS.index(l) for l in model_layers]
    else:
        raise ValueError(f"cannot map {shard_taps} shard taps to model layers {model_layers}; pass --taps-layout")
    return None if sel == list(range(shard_taps)) else sel


def quantize_taps_fp8(x):
    """x float [N, T, H] -> (uint8 fp8-e4m3 bits, float32 scale [N, T])."""
    scale = (x.abs().amax(-1).float() / FP8_MAX).clamp(min=1e-12)
    q = (x.float() / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(torch.uint8), scale


def dequant_taps(taps, scale, dtype=torch.bfloat16):
    """[..., T, H] uint8/bf16 + scale [..., T] -> [..., T*H] in dtype (fp8 -> bf16 is exact)."""
    if taps.dtype == torch.uint8:
        x = taps.view(torch.float8_e4m3fn).to(dtype) * scale.to(dtype)[..., None]
    else:
        x = taps.to(dtype)
    return x.flatten(-2)


def write_shard(path, taps, ids, nxt, doc, topk_ids=None, topk_p=None, fp8=True, tap_layers=None):
    """Reference writer (the engine produces the same layout)."""
    t = {"ids": torch.as_tensor(ids, dtype=torch.int32), "next": torch.as_tensor(nxt, dtype=torch.int32),
         "doc": torch.as_tensor(doc, dtype=torch.int32)}
    if fp8:
        t["taps"], t["tap_scale"] = quantize_taps_fp8(taps)
    else:
        t["taps"] = taps.to(torch.bfloat16)
    if topk_ids is not None:
        t["topk_ids"] = torch.as_tensor(topk_ids, dtype=torch.int32)
        t["topk_p"] = torch.as_tensor(topk_p, dtype=torch.float16)
    meta = {"tap_layers": ",".join(str(int(l)) for l in tap_layers)} if tap_layers is not None else None
    save_file({k: v.contiguous() for k, v in t.items()}, path, metadata=meta)


def list_shards(data):
    if os.path.isfile(data):
        return [data]
    files = sorted(glob.glob(os.path.join(data, "**", "*.safetensors"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no .safetensors shards under {data}")
    return files


class Shard:
    def __init__(self, path):
        self.path, self._f = path, None
        with safe_open(path, "pt") as f:
            keys = set(f.keys())
            self.ids = f.get_tensor("ids").numpy().astype(np.int64)
            self.next = f.get_tensor("next").numpy().astype(np.int64)
            self.doc = f.get_tensor("doc").numpy().astype(np.int64)
            ts = f.get_slice("taps")
            self.tap_shape = tuple(ts.get_shape()[1:])
            self.tap_dtype = ts.get_dtype()
            self.soft_k = f.get_slice("topk_ids").get_shape()[1] if "topk_ids" in keys else 0
            tl = (f.metadata() or {}).get("tap_layers")
            self.tap_layers = [int(x) for x in tl.split(",")] if tl else None
        self.fp8 = "tap_scale" in keys
        if not self.fp8 and self.tap_dtype not in ("BF16", "bf16"):
            raise ValueError(f"{path}: taps must be fp8 (uint8/F8_E4M3 + tap_scale) or bf16, got {self.tap_dtype}")
        self.n = len(self.ids)
        start = np.zeros(self.n, dtype=np.int64)
        brk = np.flatnonzero(self.doc[1:] != self.doc[:-1]) + 1
        start[brk] = brk
        self.docstart = np.maximum.accumulate(start)

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_f"] = None
        return s

    def read(self, key, a, b):
        if self._f is None:
            self._f = safe_open(self.path, "pt")
        t = self._f.get_slice(key)[a:b]
        return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


class BlockDataset(IterableDataset):
    def __init__(self, data, block_size, ctx_window, mask_token_id, seg_len=4096, anchors=64, seed=0,
                 num_samples=None, model_tap_layers=None, taps_layout=None, min_context=0):
        self.shards = [Shard(p) for p in list_shards(data)]
        fmt = {(s.fp8, s.tap_shape, tuple(s.tap_layers or ())) for s in self.shards}
        if len(fmt) != 1:
            raise ValueError(f"all shards must share tap format/shape/layers, got {fmt}")
        self.fp8, self.tap_shape, layers = fmt.pop()
        self.tap_sel = None
        if model_tap_layers is not None:
            self.tap_sel = resolve_tap_layout(self.tap_shape[0], list(layers), list(model_tap_layers), taps_layout)
        elif taps_layout is not None:
            raise ValueError("taps_layout needs model_tap_layers")
        self.min_ctx = min_context
        self.soft_k = max(s.soft_k for s in self.shards)
        self.K, self.ctxw, self.mask_id = block_size, ctx_window, mask_token_id
        self.L, self.A, self.seed, self.num_samples = seg_len, anchors, seed, num_samples
        w = np.array([s.n for s in self.shards], dtype=np.float64)
        self.w = w / w.sum()

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = np.random.default_rng([self.seed, wid])
        n = None if self.num_samples is None else len(range(wid, self.num_samples, nw))
        i = 0
        while n is None or i < n:
            yield self.sample(rng)
            i += 1

    def sample(self, rng):
        K, L, A = self.K, self.L, self.A
        for _ in range(100):
            si = int(rng.choice(len(self.shards), p=self.w))
            sh = self.shards[si]
            s0 = int(rng.integers(0, max(1, sh.n - L + 1)))
            e = min(s0 + L, sh.n)
            p = np.arange(s0, e - K + 1)
            ok = ((sh.docstart[p + K - 1] == sh.docstart[p]) & (np.maximum(sh.docstart[p], p - self.ctxw) >= s0)
                  & (p - sh.docstart[p] >= self.min_ctx))
            cand = p[ok]
            if len(cand):
                break
        else:
            raise RuntimeError("no valid anchor found; documents shorter than block_size (+ min context)?")
        pick = np.sort(rng.choice(cand, size=min(A, len(cand)), replace=False))
        na = len(pick)
        off = np.arange(K - 1)
        lab_rows = pick[:, None] + off                      # rows p .. p+K-2
        out = {}
        taps = sh.read("taps", s0, e)
        scale = sh.read("tap_scale", s0, e).float() if sh.fp8 else torch.ones(e - s0, taps.shape[1])
        if self.tap_sel is not None:
            taps, scale = taps[:, self.tap_sel], scale[:, self.tap_sel]
        doc = torch.full((L,), -1, dtype=torch.long)
        doc[: e - s0] = torch.from_numpy(sh.doc[s0:e])
        if e - s0 < L:
            taps = torch.cat([taps, taps.new_zeros(L - (e - s0), *taps.shape[1:])])
            scale = torch.cat([scale, scale.new_ones(L - (e - s0), scale.shape[1])])
        out.update(taps=taps, tap_scale=scale, doc=doc, seg_start=torch.tensor(s0), shard=torch.tensor(si))
        anchors = np.zeros(A, dtype=np.int64)
        anchors[:na] = pick - s0
        valid = np.zeros(A, dtype=bool)
        valid[:na] = True
        tokens = np.full((A, K), self.mask_id, dtype=np.int64)
        tokens[:na, 0] = sh.ids[pick]
        labels = np.zeros((A, K - 1), dtype=np.int64)
        labels[:na] = sh.next[lab_rows]
        chain = np.zeros((A, K - 1), dtype=bool)
        chain[:na] = sh.ids[lab_rows + 1] == sh.next[lab_rows]
        out.update(anchors=torch.from_numpy(anchors), anchor_valid=torch.from_numpy(valid),
                   tokens=torch.from_numpy(tokens), labels=torch.from_numpy(labels), chain_ok=torch.from_numpy(chain))
        if self.soft_k:
            ti = torch.zeros(A, K - 1, self.soft_k, dtype=torch.long)
            tp = torch.zeros(A, K - 1, self.soft_k, dtype=torch.float32)
            hs = torch.zeros(A, dtype=torch.bool)
            if sh.soft_k:
                rel = torch.from_numpy(lab_rows - s0)
                ti[:na, :, : sh.soft_k] = sh.read("topk_ids", s0, e).long()[rel]
                tp[:na, :, : sh.soft_k] = sh.read("topk_p", s0, e).float()[rel]
                hs[:na] = True
            out.update(topk_ids=ti, topk_p=tp, has_soft=hs)
        return out


def to_device(batch, device, dtype=torch.bfloat16):
    """Move a collated batch to device and dequantize taps there into 'feats'."""
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    b["feats"] = dequant_taps(b.pop("taps"), b.pop("tap_scale"), dtype)
    return b


def make_loader(ds, batch, workers=0):
    return torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=torch.cuda.is_available(),
                                       persistent_workers=workers > 0)
