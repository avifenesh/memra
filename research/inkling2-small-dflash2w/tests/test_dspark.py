import json
import os

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import dspark
from data import BlockDataset, make_loader, to_device, write_shard
from dspark import DSpark, DSparkW, load_mtp, map_mtp, mtp_header
from model import DrafterConfig, build_model, compute_loss
from conftest import ROOT

FIX = os.path.join(ROOT, "tests", "fixtures")
CASES = os.path.join(FIX, "omlx_dspark_cases.safetensors")


def fixture_cfg(arch="dspark", **kw):
    with safe_open(CASES, "pt") as f:
        c = json.loads(f.metadata()["config"])
    d = dict(target_hidden=c["hidden_size"], hidden=c["hidden_size"], layers=c["num_hidden_layers"],
             heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"],
             intermediate=c["intermediate_size"], rms_eps=c["rms_norm_eps"], rope_theta=c["rope_theta"],
             local_layer_ids=c["local_layer_ids"], sliding_window=c["sliding_window"], block_size=c["block_size"],
             markov_rank=c["markov_rank"], target_layer_ids=c["target_layer_ids"], vocab_size=c["vocab_size"],
             unpadded_vocab_size=c["unpadded_vocab_size"], logit_softcap=c["final_logit_softcapping"], conv=False,
             mask_token_id=c["vocab_size"] - 1, draft_vocab=48, base_rank=c["hidden_size"], arch=arch)
    d.update(kw)
    return DrafterConfig.from_dict(d)


def target_tensors():
    t = load_file(os.path.join(FIX, "tiny_target.safetensors"))
    return t["model.llm.embed.weight"], t["model.llm.unembed.weight"], t["model.llm.embed_norm.weight"]


def shipped(**kw):
    m = DSpark(fixture_cfg(**kw))
    load_mtp(m, os.path.join(FIX, "tiny_mtp.safetensors"))
    m.set_target(*target_tensors())
    return m.eval()


def segment(m, ctx, anchor_ids, anchors, docs=None, L=None, seed=0):
    """One segment [1, L] whose rows j < len(ctx) are ctx; anchors are row indices."""
    c = m.cfg
    g = torch.Generator().manual_seed(seed)
    L = L or ctx.shape[0] + 1
    feats = 50 * torch.randn(1, L, c.n_taps * c.hidden, generator=g)   # rows not in ctx: loud garbage
    feats[0, : ctx.shape[0]] = ctx
    doc = torch.zeros(1, L, dtype=torch.long) if docs is None else docs
    A = len(anchors)
    tokens = torch.full((1, A, c.block_size), c.mask_token_id)
    tokens[0, :, 0] = torch.tensor(anchor_ids)
    return feats, doc, torch.tensor([anchors]), tokens


needs_fixture = pytest.mark.skipif(not os.path.exists(CASES), reason="oMLX fixture not generated")


@needs_fixture
def test_parity_with_omlx_dspark():
    """Proposals and per-step logits equal the real oMLX Inkling-2 DSpark (fp32, tiny config), including a
    context longer than the 5-row window."""
    m = shipped()
    m.record_logits = True
    cases = load_file(CASES)
    n_cases = len([k for k in cases if k.endswith(".tokens")])
    assert n_cases == 4
    for ci in range(n_cases):
        ctx, anchor = cases[f"case{ci}.context"], int(cases[f"case{ci}.anchor"][0])
        n = ctx.shape[0]
        out = m(*segment(m, ctx, [anchor], [n]))
        got = out["drafts"][0, 0]
        assert got.tolist() == cases[f"case{ci}.tokens"].tolist(), ci
        lg, ref = out["step_logits"][0, 0], cases[f"case{ci}.step_logits"]
        fin = torch.isfinite(ref)
        assert torch.equal(fin, torch.isfinite(lg)) and fin[:, :60].all() and not fin[:, 60:].any()
        assert torch.allclose(lg[fin], ref[fin], atol=2e-4, rtol=1e-4), (ci, (lg[fin] - ref[fin]).abs().max())


@needs_fixture
def test_census_and_dspark_w_mapping():
    h = mtp_header(os.path.join(FIX, "tiny_mtp.safetensors"))
    full = map_mtp(DSpark(fixture_cfg()), h)
    assert not full["missing"] and not full["shape_mismatch"] and not full["dropped"]
    assert len(full["mapped"]) == len(h) == 3 + 15 * 3 + 6
    w = map_mtp(DSparkW(fixture_cfg("dspark_w")), h)
    assert not w["missing"] and not w["shape_mismatch"]
    assert sorted(w["dropped"]) == sorted(k for k in h if k.startswith("markov_head."))


@needs_fixture
def test_batched_anchors_and_docs_do_not_leak():
    m = shipped()
    g = torch.Generator().manual_seed(3)
    L = 40
    feats = torch.randn(1, L, m.cfg.n_taps * m.cfg.hidden, generator=g)
    doc = torch.zeros(1, L, dtype=torch.long)
    doc[0, 20:] = 1
    anchors, ids = [3, 12, 21, 30], [5, 9, 13, 17]
    tokens = torch.full((1, 4, m.cfg.block_size), m.cfg.mask_token_id)
    tokens[0, :, 0] = torch.tensor(ids)
    m.record_logits = True
    allb = m(feats, doc, torch.tensor([anchors]), tokens)
    for i, p in enumerate(anchors):
        one = m(feats, doc, torch.tensor([[p]]), tokens[:, i:i + 1])
        assert torch.equal(one["drafts"][0, 0], allb["drafts"][0, i])
        assert torch.allclose(one["step_logits"][0, 0], allb["step_logits"][0, i], atol=1e-5)
    # anchor 21 is in doc 1 (starts at 20): its context is row 20 only; rows < 20 must not matter
    f2 = feats.clone()
    f2[0, :20] += 3.0
    o2 = m(f2, doc, torch.tensor([[21]]), tokens[:, 2:3])
    assert torch.allclose(o2["step_logits"], allb["step_logits"][:, 2:3], atol=1e-5)
    # window: anchor 30 sees rows 25..29 (5 = sliding_window - 1); row 24 must not matter, row 25 must
    f3 = feats.clone()
    f3[0, 24] += 3.0
    assert torch.allclose(m(f3, doc, torch.tensor([[30]]), tokens[:, 3:4])["step_logits"], allb["step_logits"][:, 3:4],
                          atol=1e-5)
    f3[0, 25] += 3.0
    assert not torch.allclose(m(f3, doc, torch.tensor([[30]]), tokens[:, 3:4])["step_logits"],
                              allb["step_logits"][:, 3:4], atol=1e-5)


@needs_fixture
def test_global_ctx_widens_only_global_layers():
    m = shipped(global_ctx=10)
    assert m.cfg.max_ctx_window == 10 and m.local_layers() == {0, 2}
    g = torch.Generator().manual_seed(4)
    feats = torch.randn(1, 30, m.cfg.n_taps * m.cfg.hidden, generator=g)
    doc = torch.zeros(1, 30, dtype=torch.long)
    tok = torch.full((1, 1, m.cfg.block_size), m.cfg.mask_token_id)
    tok[0, 0, 0] = 3
    a = torch.tensor([[25]])
    m.record_logits = True
    base = m(feats, doc, a, tok)["step_logits"]
    f = feats.clone()
    f[0, 17] += 3.0                       # outside the local window (20..24), inside global (15..24)
    assert not torch.allclose(m(f, doc, a, tok)["step_logits"], base, atol=1e-5)
    m.cfg.global_ctx = 0
    base0 = m(feats, doc, a, tok)["step_logits"]
    assert torch.allclose(m(f, doc, a, tok)["step_logits"], base0, atol=1e-5)


def make_w(seed=0, **kw):
    torch.manual_seed(seed)
    m = DSparkW(fixture_cfg("dspark_w", **kw))
    load_mtp(m, os.path.join(FIX, "tiny_mtp.safetensors"))
    emb, unemb, en = target_tensors()
    m.set_embedding(emb)
    m.set_embed_norm(en)
    return m, unemb


@needs_fixture
def test_dspark_w_trunk_equals_dspark_and_svd_readout(tmp_path):
    m, unemb = make_w()
    ref = shipped()
    feats, doc, anchors, tokens = segment(ref, torch.randn(12, ref.cfg.n_taps * 32), [4, 8], [6, 11], L=20)
    z_ref = ref.trunk(feats, doc, anchors, tokens)
    assert torch.allclose(m.trunk(feats, doc, anchors, tokens), z_ref, atol=1e-6)
    # svd init at full rank (rank = hidden): U = unembed[d2t] z exactly, DSpark's base logits on the draft vocab
    import svd_init
    d2t = torch.arange(2, 50)
    W, V, S, _ = svd_init.low_rank(unemb[d2t].float(), 32, "full")
    p = str(tmp_path / "init.safetensors")
    save_file({"d2t": d2t, "w_base": W.contiguous(), "v_r": V.contiguous()}, p)
    m.load_svd_init(p)
    U = m(feats, doc, anchors, tokens)["U"]
    want = z_ref[:, :, 1:] @ unemb[d2t].float().T
    assert torch.allclose(U, want, atol=1e-4)
    assert torch.equal(m.d2t, d2t) and (m.t2d >= 0).sum() == 48


@needs_fixture
@pytest.mark.parametrize("kw", [{}, {"refine": True, "selector": True}])
def test_dspark_w_forward_backward_ckpt(kw):
    m, _ = make_w(**kw)
    g = torch.Generator().manual_seed(1)
    feats = torch.randn(2, 24, m.cfg.n_taps * 32, generator=g)
    doc = torch.zeros(2, 24, dtype=torch.long)
    doc[1, 12:] = 1
    anchors = torch.tensor([[3, 9, 15], [5, 13, 18]])
    tokens = torch.full((2, 3, 4), m.cfg.mask_token_id)
    tokens[:, :, 0] = torch.randint(0, 60, (2, 3), generator=g)
    b = dict(labels=torch.randint(0, 48, (2, 3, 3), generator=g), anchor_valid=torch.ones(2, 3, dtype=torch.bool),
             tokens=tokens)
    loss, met = compute_loss(m, m(feats, doc, anchors, tokens), b)
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, missing
    assert m.fuse_weight.grad[:-1].abs().sum() > 0 and m.mask_embed.grad.abs().sum() > 0
    assert torch.all(m.fuse_weight.grad[-1] == 0)                 # Markov-head row: unused by dspark_w
    g1 = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad()
    m.grad_ckpt = True
    m.train()
    loss2, _ = compute_loss(m, m(feats, doc, anchors, tokens), b)
    loss2.backward()
    assert torch.allclose(loss, loss2)
    for n, p in m.named_parameters():
        assert torch.allclose(p.grad, g1[n], atol=1e-6, rtol=1e-4), n
    names = {id(p) for p in m.trunk_parameters()}
    assert id(m.w_z.weight) not in names and id(m.layers[0].self_attn.k_proj_ctx.weight) in names
    assert build_model(m.cfg).__class__ is DSparkW


def test_tap_layout_selection(tmp_path):
    from data import resolve_tap_layout
    L8 = dspark.DSPARK_TAP_LAYERS
    assert resolve_tap_layout(8, None, [5, 23, 41, 48]) == [0, 3, 6, 7]          # DSpark default order
    assert resolve_tap_layout(8, L8, L8) is None
    assert resolve_tap_layout(4, None, [5, 23, 41, 48]) is None
    assert resolve_tap_layout(8, None, [5, 23, 41, 48], "1,2,3,4") == [1, 2, 3, 4]
    assert resolve_tap_layout(8, [48, 41, 35, 29, 23, 17, 11, 5], [5, 23, 41, 48]) == [7, 4, 1, 0]
    with pytest.raises(ValueError):
        resolve_tap_layout(8, [1, 2, 3, 4, 6, 7, 8, 9], [5, 23, 41, 48])
    # 8-tap shard, tap t of row i = i + 1000 t (exact in bf16 for small values: use bf16 shard)
    n, H = 200, 16
    ids = torch.arange(n) % 50
    doc = torch.arange(n) // 40
    taps = torch.zeros(n, 8, H)
    for t in range(8):
        taps[:, t] = (t + 1) * 1.0
    p = str(tmp_path / "s.safetensors")
    write_shard(p, taps, ids, (ids + 1) % 50, doc, fp8=False, tap_layers=L8)
    for want, layout in (([5, 23, 41, 48], None), (L8, None), ([5, 23, 41, 48], "7,6,5,4")):
        ds = BlockDataset(p, 4, 10, 49, seg_len=64, anchors=8, seed=0, num_samples=4, model_tap_layers=want,
                          taps_layout=layout, min_context=1)
        b = to_device(next(iter(make_loader(ds, 2))), "cpu", torch.float32)
        f = b["feats"].view(2, 64, len(want), H)[:, :, :, 0]
        sel = [int(x) for x in layout.split(",")] if layout else [L8.index(l) for l in want]
        assert torch.equal(f[0, 0], torch.tensor([s + 1.0 for s in sel]))
        sh = ds.shards[0]
        for i in range(2):
            s0 = b["seg_start"][i].item()
            for a in b["anchors"][i][b["anchor_valid"][i]].tolist():
                assert s0 + a - sh.docstart[s0 + a] >= 1                         # min_context=1
