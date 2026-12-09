import pytest
import torch

from model import Drafter, DrafterConfig, DynConv2Tap, acceptance, block_mask, compute_loss
from conftest import TINY


def make_inputs(c, B=2, L=48, A=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(B, L, 4 * c.target_hidden, generator=g)
    doc = torch.zeros(B, L, dtype=torch.long)
    doc[1, 20:] = 1
    anchors = torch.tensor([[10, 20, 30, 40], [5, 25, 30, 39]])
    tokens = torch.full((B, A, c.block_size), c.mask_token_id)
    tokens[:, :, 0] = torch.randint(0, 900, (B, A), generator=g)
    labels = torch.randint(0, 300, (B, A, c.block_size - 1), generator=g)
    return dict(feats=feats, doc=doc, anchors=anchors, tokens=tokens, labels=labels,
                anchor_valid=torch.ones(B, A, dtype=torch.bool), chain_ok=torch.ones(B, A, c.block_size - 1, dtype=torch.bool))


def model_for(**kw):
    torch.manual_seed(0)
    c = DrafterConfig(**{**TINY, **kw})
    m = Drafter(c)
    m.set_embedding(torch.randn(c.vocab_size, c.target_hidden))
    return m


def run(m, b):
    return m(b["feats"], b["doc"], b["anchors"], b["tokens"])


@pytest.mark.parametrize("kw", [{}, {"refine": True}, {"selector": True}, {"refine": True, "selector": True}, {"conv": False}])
def test_forward_backward(kw):
    m = model_for(**kw)
    b = make_inputs(m.cfg)
    out = run(m, b)
    assert out["base"].shape == (2, 4, 7, m.cfg.draft_vocab)
    loss, met = compute_loss(m, out, b, alpha=0.7)
    loss.backward()
    assert torch.isfinite(loss)
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, missing
    d = m.draft(out, b["tokens"])
    assert d.shape == (2, 4, 7) and torch.all(m.t2d[d] >= 0)


def test_mask_semantics():
    c = DrafterConfig(**TINY)
    doc = torch.tensor([[0] * 10 + [1] * 50])
    m = block_mask(doc, torch.tensor([[45, 12]]), K=c.block_size, ctx_window=c.ctx_window)[0, 0]
    L = 60
    row = m[0, :L]                       # anchor 45, doc 1, window 32 -> rows 13..44
    assert row.nonzero().flatten().tolist() == list(range(13, 45))
    row = m[8, :L]                       # anchor 12 (doc 1 starts at 10) -> rows 10, 11
    assert row.nonzero().flatten().tolist() == [10, 11]
    assert m[0, L:L + 8].all() and not m[0, L + 8:].any()


def test_context_locality():
    """Block outputs depend only on in-window, same-doc context before the anchor and on their own block."""
    m = model_for().eval()
    b = make_inputs(m.cfg)
    base = run(m, b)["U"]
    b2 = {k: v.clone() for k, v in b.items()}
    b2["feats"][0, 30:] += 5.0                # rows >= 30: not context of anchors 10/20/30, context of anchor 40
    b2["feats"][1, :20] += 5.0                # sample 1 doc 0: anchors 25/30/39 are in doc 1
    b2["tokens"][1, 0, 0] = 7                 # another block's anchor token
    out = run(m, b2)["U"]
    assert torch.allclose(out[0, :3], base[0, :3], atol=1e-5)
    assert not torch.allclose(out[0, 3], base[0, 3])
    assert torch.allclose(out[1, 1:], base[1, 1:], atol=1e-5)
    assert not torch.allclose(out[1, 0], base[1, 0])
    b3 = {k: v.clone() for k, v in b.items()}
    b3["feats"][0, 9] += 5.0                  # inside window of anchor 10
    assert not torch.allclose(run(m, b3)["U"][0, 0], base[0, 0])


def test_conv_identity_at_init_and_causal():
    conv = DynConv2Tap(64, 16)
    x = torch.randn(2, 16, 64)
    assert torch.equal(conv(x, 8), x)
    with torch.no_grad():
        conv.base[1].fill_(1.0)
    y = conv(x, 8).view(2, 2, 8, 64)
    xv = x.view(2, 2, 8, 64)
    assert torch.allclose(y[:, :, 0], xv[:, :, 0]) and torch.allclose(y[:, :, 1:], xv[:, :, 1:] + xv[:, :, :-1])


def test_grad_checkpoint_equivalence():
    m = model_for(refine=True)
    b = make_inputs(m.cfg)
    l1, _ = compute_loss(m, run(m, b), b)
    l1.backward()
    g1 = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad()
    m.grad_ckpt = True
    l2, _ = compute_loss(m, run(m, b), b)
    l2.backward()
    assert torch.allclose(l1, l2)
    for n, p in m.named_parameters():
        assert torch.allclose(p.grad, g1[n], atol=1e-6, rtol=1e-4), n


def test_acceptance():
    d = torch.tensor([[1, 2, 3, 4], [1, 9, 3, 4], [1, 2, 3, 4]])
    lab = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]])
    ch = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 1]]).bool()
    al, acc = acceptance(d, lab, ch, torch.ones(3, dtype=torch.bool))
    assert al.tolist() == [5.0, 2.0, 3.0]


def test_oom_labels_ignored():
    m = model_for()
    b = make_inputs(m.cfg)
    b["labels"][0] = 900                       # outside draft vocab (first 256 ids by default)
    b["labels"][1] %= 256
    out = run(m, b)
    loss, met = compute_loss(m, out, b)
    assert torch.isfinite(loss) and abs(met["oom_rate"] - 0.5) < 1e-6
