"""Build the masked draft vocabulary and the rank-r Wavefront base W_base.

1. Count target greedy next tokens ("next") over the training shards; draft vocab =
   top-N ids by frequency (mask token excluded), stored sorted ascending (d2t,
   EAGLE-3 style; t2d is derived as its inverse).
2. lm_head_masked = lm_head[d2t] = U S V^T;  W_base = U_r S_r [N, r];  V_r [Ht, r].
   The model sets W_z = V_r^T pinv(proj) at load time (see model.load_svd_init).

Methods: 'full' torch.linalg.svd (default on GPU, fp32), 'gram' eigh of the fp64
Gram matrix A^T A (exact, default on CPU, ~1.4 TFLOP fp64 at N=32768, Ht=4608),
'lowrank' torch.svd_lowrank (randomized).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from safetensors.torch import save_file

from data import Shard, list_shards
from target_io import load_target_tensor


def count_tokens(data, vocab_size):
    counts = np.zeros(vocab_size, dtype=np.int64)
    for p in list_shards(data):
        nxt = Shard(p).next
        counts += np.bincount(nxt[(nxt >= 0) & (nxt < vocab_size)], minlength=vocab_size)
    return torch.from_numpy(counts)


def build_vocab(counts, n, exclude=()):
    c = counts.clone().double()
    c[list(exclude)] = -1                         # never drafted
    order = torch.sort(-c, stable=True).indices   # most frequent first, ties -> lower id
    d2t = order[:n].sort().values
    total = counts.sum().clamp(min=1)
    return d2t, (counts[d2t].sum() / total).item()


def low_rank(A, rank, method, oversample=64, niter=6):
    """A [N, Ht] -> (W_base = U_r S_r [N, r], V_r [Ht, r], S_r, energy fraction)."""
    if method == "full":
        U, S, Vh = torch.linalg.svd(A.float(), full_matrices=False)
        US, V, S = U[:, :rank] * S[:rank], Vh[:rank].T, S[:rank]
    elif method == "gram":
        A64 = A.double()
        ev, evec = torch.linalg.eigh(A64.T @ A64)
        idx = ev.argsort(descending=True)[:rank]
        V, S = evec[:, idx], ev[idx].clamp(min=0).sqrt()
        US = A64 @ V
    elif method == "lowrank":
        U, S, V = torch.svd_lowrank(A.float(), q=min(rank + oversample, min(A.shape)), niter=niter)
        US, V, S = U[:, :rank] * S[:rank], V[:, :rank], S[:rank]
    else:
        raise ValueError(method)
    energy = (S.double().pow(2).sum() / A.double().pow(2).sum()).item()
    return US.float(), V.float(), S.float(), energy


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="target checkpoint dir / index json / safetensors")
    ap.add_argument("--data", required=True, help="training shards (for token counts)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--rank", type=int, default=512)
    ap.add_argument("--vocab-size", type=int, default=201024)
    ap.add_argument("--target-hidden", type=int, default=4608)
    ap.add_argument("--mask-token-id", type=int, default=200056)
    ap.add_argument("--lm-head-name", default=None)
    ap.add_argument("--method", choices=["auto", "full", "gram", "lowrank"], default="auto")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    t0 = time.time()
    counts = count_tokens(a.data, a.vocab_size)
    d2t, coverage = build_vocab(counts, a.n, exclude=[a.mask_token_id] if a.mask_token_id < a.vocab_size else [])
    head, head_name = load_target_tensor(a.target, "lm_head", a.lm_head_name,
                                         expect_shape=(a.vocab_size, a.target_hidden))
    A = head[d2t].to(a.device, torch.float32)
    del head
    method = a.method if a.method != "auto" else ("full" if A.is_cuda else "gram")
    W, V, S, energy = low_rank(A, a.rank, method)
    rel = ((W @ V.T - A).norm() / A.norm()).item()
    meta = {"lm_head": head_name, "n": a.n, "rank": a.rank, "method": method, "label_coverage": coverage,
            "energy_rank_r": energy, "rel_fro_err": rel, "seconds": round(time.time() - t0, 1)}
    save_file({"d2t": d2t.long().contiguous(), "counts": counts.contiguous(), "w_base": W.cpu().contiguous(),
               "v_r": V.cpu().contiguous(), "s": S.cpu().contiguous()}, a.out, metadata={"meta": json.dumps(meta)})
    print(json.dumps(meta))
    return meta


if __name__ == "__main__":
    main()
