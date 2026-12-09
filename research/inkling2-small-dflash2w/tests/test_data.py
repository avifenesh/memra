import numpy as np
import torch

from data import BlockDataset, Shard, dequant_taps, list_shards, make_loader, quantize_taps_fp8, to_device
from conftest import TINY, tap_table


def test_fp8_taps_roundtrip():
    x = torch.randn(50, 4, 64) * torch.logspace(-3, 2, 50)[:, None, None]
    q, s = quantize_taps_fp8(x)
    dq = dequant_taps(q, s, torch.float32).view_as(x)
    rel = ((dq - x).norm(dim=-1) / x.norm(dim=-1)).max().item()
    assert q.dtype == torch.uint8 and rel < 0.04


def check_ds(path, fp8):
    K, ctxw = TINY["block_size"], TINY["sliding_window"] - TINY["block_size"]
    ds = BlockDataset(path, K, ctxw, TINY["mask_token_id"], seg_len=64, anchors=8, seed=3, num_samples=20)
    sh = {p: Shard(p) for p in list_shards(path)}
    R = tap_table()
    for b in make_loader(ds, 4):
        assert b["taps"].dtype == (torch.uint8 if fp8 else torch.bfloat16)
        b = to_device(b, "cpu", torch.float32)
        for i in range(4):
            for a in range(8):
                if not b["anchor_valid"][i, a]:
                    continue
                p = b["anchors"][i, a].item()
                doc = b["doc"][i]
                assert (doc[p:p + K] == doc[p]).all()                      # block inside one document
                tok = b["tokens"][i, a]
                assert (tok[1:] == TINY["mask_token_id"]).all()
                # labels are the greedy chain of the anchor token: next = (id + 1) % 300
                assert b["labels"][i, a, 0].item() == (tok[0].item() + 1) % 300
                # row p of the segment holds the taps of the anchor token itself (fp8 / bf16 error only)
                f, ref = b["feats"][i, p].view(4, -1), R[tok[0]]
                assert ((f - ref).norm() / ref.norm()).item() < 0.06
        assert torch.isfinite(b["feats"]).all()
    return ds


def test_dataset_fp8_soft(world):
    ds = check_ds(world["data"], fp8=True)
    assert ds.soft_k == 8
    b = next(iter(make_loader(ds, 2)))
    v = b["anchor_valid"]
    assert torch.equal(b["topk_ids"][..., 0][v], b["labels"][v])        # top-1 soft id == greedy label


def test_dataset_bf16(world):
    ds = check_ds(world["data_bf16"], fp8=False)
    assert ds.soft_k == 0
    b = next(iter(make_loader(ds, 2)))
    assert "topk_ids" not in b


def test_context_window_inside_segment(world):
    K, ctxw = TINY["block_size"], TINY["sliding_window"] - TINY["block_size"]
    ds = BlockDataset(world["data"], K, ctxw, TINY["mask_token_id"], seg_len=64, anchors=16, seed=0, num_samples=50)
    shards = ds.shards
    for s in ds:
        sh, s0 = shards[s["shard"].item()], s["seg_start"].item()
        doc, anc = s["doc"].numpy(), s["anchors"][s["anchor_valid"]].numpy()
        for p in anc:
            g = s0 + p
            assert max(sh.docstart[g], g - ctxw) >= s0          # full same-doc context window is in the segment
            assert p + K <= len(doc) and (doc[p:p + K] == doc[p]).all()
            assert (sh.doc[g:g + K] == sh.doc[g]).all()
