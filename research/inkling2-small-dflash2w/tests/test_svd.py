import torch
from safetensors.torch import load_file

import svd_init
from model import Drafter, DrafterConfig
from target_io import find_tensor, load_target_tensor
from conftest import TINY


def test_loader_picks_text_trunk_tensors(world):
    name, f = find_tensor(world["target"], "embed")
    assert name == "model.llm.embed_tokens.weight" and f.endswith("00001-of-00002.safetensors")
    t, name = load_target_tensor(world["target"], "lm_head", expect_shape=(1000, 64))
    assert name == "model.llm.lm_head.weight" and torch.equal(t, world["head"])


def test_low_rank_methods_agree():
    torch.manual_seed(0)
    A = torch.randn(300, 64) @ torch.diag(torch.logspace(0, -2, 64)) @ torch.linalg.qr(torch.randn(64, 64))[0]
    ref = None
    for m in ("full", "gram", "lowrank"):
        W, V, S, e = svd_init.low_rank(A, 16, m)
        approx = W @ V.T
        if ref is None:
            ref = approx
        assert W.shape == (300, 16) and V.shape == (64, 16)
        assert torch.allclose(V.T @ V, torch.eye(16), atol=1e-4)
        assert ((approx - ref).norm() / ref.norm()).item() < 2e-3, m


def test_svd_init_end_to_end(world, tmp_path):
    out = str(tmp_path / "init.safetensors")
    meta = svd_init.main(["--target", world["target"], "--data", world["data"], "--out", out, "--n", "256",
                          "--rank", "16", "--vocab-size", "1000", "--target-hidden", "64", "--mask-token-id", "999"])
    t = load_file(out)
    d2t = t["d2t"]
    assert d2t.numel() == 256 and torch.equal(d2t, d2t.sort().values) and 999 not in d2t.tolist()
    # top-256 by count: every chosen id is at least as frequent as every excluded one
    c = t["counts"]
    excl = torch.ones(1000, dtype=torch.bool)
    excl[d2t] = False
    assert c[d2t].min() >= c[excl].max()
    head = world["head"].float()[d2t]
    rel = ((t["w_base"] @ t["v_r"].T - head).norm() / head.norm()).item()
    assert abs(rel - meta["rel_fro_err"]) < 1e-4 and rel < 0.2      # head is rank-16 + noise
    m = Drafter(DrafterConfig(**{**TINY, "base_rank": 16}))
    m.load_svd_init(out, "pinv")
    assert torch.equal(m.d2t, d2t) and torch.equal(m.t2d[d2t], torch.arange(256))
    assert (m.t2d >= 0).sum() == 256
    # W_base W_z proj == W_base V_r^T pinv(P) P = W_base V_r^T (proj is semi-orthogonal, so pinv(P) P is a projector
    # onto its row space; with Ht == hidden it is the identity)
    eff = m.w_base.weight @ m.w_z.weight @ m.proj.weight
    assert torch.allclose(eff, t["w_base"] @ t["v_r"].T, atol=1e-3)
