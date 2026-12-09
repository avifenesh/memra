"""DSpark block drafter of Inkling-2-Small (mtp.safetensors) in torch, and DSpark-seeded DFlash2-W.

Semantics follow the oMLX implementation (omlx/patches/inkling2/dspark.py +
omlx/speculative/dflash/drafter.py, the only runnable reference here; it was written from
the vLLM image's vllm/models/inkling2/nvidia/dspark.py). Per block of anchor p:

* context = target taps of rows j < p (8 taps: layers [5,11,17,23,29,35,41] = partial block sum
  entering that layer, 48 = final-norm output). Every layer i mixes the raw taps with its own
  softmax weights, alpha_i = softmax(fuse_weight[i]) (fuse_weight is [layers + 1, taps]; the last
  row is the Markov head's), then RMSNorm with layers.i.dflare_norm; the mix goes through the
  layer's own context projections: k = k_norm_ctx(k_proj_ctx(mix)), v = v_proj_ctx(mix).
* block input = [embed_norm(embed[anchor]), mask_embed x (K-1)] (target embedding + target
  embed_norm, trained mask vector). Qwen3-style pre-norm layers (q/k RMSNorm, RoPE theta 1e6
  on absolute positions, GQA 48/8, SwiGLU 18432). Block queries attend, without a causal mask,
  to the newest sliding_window - 1 = 1023 context rows and to all K block rows. oMLX applies
  that window to every layer, the "global" layer 2 included (global_ctx = 0 reproduces this;
  global_ctx = N lets global layers see N rows instead).
* draft rows = final norm of slots 1..K-1 (the anchor row does not propose).
* Markov "rnn_hidden" head, greedy, left to right, prev_0 = anchor, state_0 = 0,
  f = markov_head.dflare_norm(mix(alpha_last, taps of row p-1)):
      g = rnn_proj([state, markov_w1[prev], z_k, f])          (2r + 2H -> 3r)
      state = sigmoid(g_0) * state + (1 - sigmoid(g_0)) * tanh(g_1)
      latent = tanh(g_2)
      logits = softcap30(unembed z_k + unembed hidden_out(latent)) ; ids >= unpadded -> -inf
      prev = argmax logits
  (oMLX folds unembed @ hidden_out into a [V, r] matrix; same math.)

DSparkW (arch "dspark_w") keeps the trunk (layers, fuse_weight, dflare norms, ctx projections,
mask_embed, embedding input path, final norm) loaded from mtp.safetensors and replaces the Markov
head + full unembed with the Wavefront rank-r masked base readout U = W_base W_z z
(W_z [r, 4608] := V_r^T, W_base := U_r S_r of unembed[d2t]).
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model import Drafter, DrafterConfig, RMSNorm, Refiner, Selector, apply_rope, block_mask, rope

DSPARK_TAP_LAYERS = [5, 11, 17, 23, 29, 35, 41, 48]
DSPARK_DEFAULTS = dict(
    target_hidden=4608, hidden=4608, layers=5, intermediate=18432, heads=48, kv_heads=8, head_dim=128,
    rms_eps=1e-6, rope_theta=1e6, local_layer_ids=[0, 1, 3, 4], sliding_window=1024, block_size=8,
    markov_rank=256, target_layer_ids=DSPARK_TAP_LAYERS, vocab_size=201024, unpadded_vocab_size=200058,
    logit_softcap=30.0, conv=False,
)
MTP_FILENAME = "mtp.safetensors"


# --- config -----------------------------------------------------------------------
def read_target_config(target):
    """config.json of the target checkpoint (dir, index json or a file inside the dir), or None."""
    if target is None:
        return None
    d = target if os.path.isdir(target) else os.path.dirname(target)
    p = os.path.join(d, "config.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def dspark_config(target=None, arch="dspark_w", **overrides):
    """DrafterConfig for the DSpark trunk: mtp_config / text_config of the target's config.json
    when present (else the Inkling-2-Small defaults above), then overrides."""
    d = dict(DSPARK_DEFAULTS)
    tc = read_target_config(target)
    if tc and tc.get("mtp_config"):
        m, t = tc["mtp_config"], tc.get("text_config") or tc
        if m.get("q_bias") or m.get("o_bias"):
            raise ValueError("DSpark with projection biases is not supported")
        if m.get("markov_head_type", "rnn_hidden") != "rnn_hidden":
            raise ValueError(f"markov_head_type {m.get('markov_head_type')!r} is not rnn_hidden")
        if m.get("sample_from_anchor"):
            raise ValueError("sample_from_anchor=True (anchor row proposes) is not implemented")
        pick = {"hidden_size": ("hidden", "target_hidden"), "num_hidden_layers": ("layers",),
                "num_attention_heads": ("heads",), "num_key_value_heads": ("kv_heads",), "head_dim": ("head_dim",),
                "intermediate_size": ("intermediate",), "rms_norm_eps": ("rms_eps",), "rope_theta": ("rope_theta",),
                "local_layer_ids": ("local_layer_ids",), "sliding_window_size": ("sliding_window",),
                "block_size": ("block_size",), "markov_rank": ("markov_rank",), "target_layer_ids": ("target_layer_ids",)}
        for src, dsts in pick.items():
            if m.get(src) is not None:
                for dst in dsts:
                    d[dst] = m[src]
        for src, dst in (("vocab_size", "vocab_size"), ("unpadded_vocab_size", "unpadded_vocab_size"),
                         ("final_logit_softcapping", "logit_softcap")):
            if t.get(src) is not None:
                d[dst] = t[src]
    d.update(arch=arch, **overrides)
    if d["target_hidden"] != d["hidden"]:
        raise ValueError("DSpark mixes taps in target width: target_hidden must equal hidden")
    return DrafterConfig.from_dict(d)


# --- trunk --------------------------------------------------------------------------
class DSparkAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        H, hd = c.hidden, c.head_dim
        self.q_proj = nn.Linear(H, c.heads * hd, bias=False)
        self.k_proj = nn.Linear(H, c.kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(H, c.kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(c.heads * hd, H, bias=False)
        self.q_norm = RMSNorm(hd, c.rms_eps)
        self.k_norm = RMSNorm(hd, c.rms_eps)
        self.k_proj_ctx = nn.Linear(H, c.kv_heads * hd, bias=False)
        self.v_proj_ctx = nn.Linear(H, c.kv_heads * hd, bias=False)
        self.k_norm_ctx = RMSNorm(hd, c.rms_eps)

    def forward(self, x, ctx, rq, rk, mask):
        c = self.c
        B, Q, _ = x.shape
        L = ctx.shape[1]
        q = apply_rope(self.q_norm(self.q_proj(x).view(B, Q, c.heads, c.head_dim)), rq)
        kb = self.k_norm(self.k_proj(x).view(B, Q, c.kv_heads, c.head_dim))
        vb = self.v_proj(x).view(B, Q, c.kv_heads, c.head_dim)
        kc = self.k_norm_ctx(self.k_proj_ctx(ctx).view(B, L, c.kv_heads, c.head_dim))
        vc = self.v_proj_ctx(ctx).view(B, L, c.kv_heads, c.head_dim)
        k = apply_rope(torch.cat([kc.to(kb.dtype), kb], 1), rk)
        v = torch.cat([vc.to(vb.dtype), vb], 1)
        rep = c.heads // c.kv_heads
        k, v = (t.transpose(1, 2).repeat_interleave(rep, 1) for t in (k, v))
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.to(q.dtype), v.to(q.dtype), attn_mask=mask)
        return self.o_proj(o.transpose(1, 2).reshape(B, Q, -1))


class DSparkMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.down_proj = nn.Linear(c.intermediate, c.hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def mix_taps(taps, alpha):
    """taps [..., T, H], alpha [T] (softmax weights) -> [..., H] = sum_t alpha_t taps_t."""
    return torch.matmul(alpha.to(taps.dtype), taps)


class DSparkLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dflare_norm = RMSNorm(c.hidden, c.rms_eps)
        self.input_layernorm = RMSNorm(c.hidden, c.rms_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.rms_eps)
        self.self_attn = DSparkAttention(c)
        self.mlp = DSparkMLP(c)

    def forward(self, h, taps, alpha, rq, rk, mask):
        ctx = self.dflare_norm(mix_taps(taps, alpha))
        h = h + self.self_attn(self.input_layernorm(h), ctx, rq, rk, mask)
        return h + self.mlp(self.post_attention_layernorm(h))


class DSparkTrunk:
    """Mixin: DSpark layers + fuse_weight + mask_embed + final norm, and the block forward."""

    def build_trunk(self, c, embed_norm_persistent):
        assert c.target_hidden == c.hidden, "DSpark mixes taps in target width"
        self.layers = nn.ModuleList(DSparkLayer(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.hidden, c.rms_eps)
        self.mask_embed = nn.Parameter(torch.zeros(c.hidden))
        self.fuse_weight = nn.Parameter(torch.zeros(c.layers + 1, c.n_taps))   # last row: Markov head
        # target embed_norm weight (frozen): anchor row = embed_norm(embed[anchor])
        self.register_buffer("embed_norm_w", torch.ones(c.hidden), persistent=embed_norm_persistent)
        self.embed = None
        self.grad_ckpt = False

    def set_embed_norm(self, w):
        self.embed_norm_w.copy_(torch.as_tensor(w).to(self.embed_norm_w))

    def local_layers(self):
        c = self.cfg
        ids = c.local_layer_ids
        return set(range(c.layers)) if ids is None else {int(i) for i in ids}

    def embed_block(self, tokens, dev, dtype):
        """tokens [B,A,K] -> block input [B,A*K,H]: anchor through embed + embed_norm, mask_embed for the rest."""
        c = self.cfg
        B, A, K = tokens.shape
        ids = tokens[:, :, 0].clamp(0, c.vocab_size - 1)         # padded (invalid) anchors may hold the mask id
        e = F.embedding(ids.to(self.embed.device), self.embed).to(dev, torch.float32)
        e = e * torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + c.rms_eps) * self.embed_norm_w.float()
        m = self.mask_embed.to(dtype).expand(B, A, K - 1, c.hidden)
        return torch.cat([e.to(dtype)[:, :, None], m], 2).reshape(B, A * K, c.hidden)

    def trunk(self, feats, doc, anchors, tokens):
        """feats [B,L,T*H] raw taps (row j = token j), doc [B,L], anchors [B,A], tokens [B,A,K].
        Returns the final-normed block hidden [B,A,K,H] (all K rows, anchor row included)."""
        c = self.cfg
        B, L, _ = feats.shape
        A, K = tokens.shape[1:]
        dev = feats.device
        dtype = self.norm.weight.dtype
        taps = feats.view(B, L, c.n_taps, c.target_hidden)
        h = self.embed_block(tokens, dev, dtype)
        alpha = torch.softmax(self.fuse_weight.float(), -1)
        pos_b = (anchors[:, :, None] + torch.arange(K, device=dev)).reshape(B, A * K)
        pos_c = torch.arange(L, device=dev)[None].expand(B, L)
        rq = rope(pos_b, c.head_dim, c.rope_theta)
        rk = rope(torch.cat([pos_c, pos_b], 1), c.head_dim, c.rope_theta)
        lmask = block_mask(doc, anchors, K, c.ctx_window)
        gmask = block_mask(doc, anchors, K, c.global_ctx) if c.global_ctx else lmask
        local = self.local_layers()
        for i, layer in enumerate(self.layers):
            mask = lmask if i in local else gmask
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                h = checkpoint(layer, h, taps, alpha[i], rq, rk, mask, use_reentrant=False)
            else:
                h = layer(h, taps, alpha[i], rq, rk, mask)
        return self.norm(h).view(B, A, K, c.hidden)


# --- shipped DSpark ------------------------------------------------------------------
class MarkovHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        r, H = c.markov_rank, c.hidden
        self.rank = r
        self.markov_w1 = nn.Embedding(c.vocab_size, r)
        self.rnn_proj = nn.Linear(2 * r + 2 * H, 3 * r, bias=True)
        self.hidden_out = nn.Linear(r, H, bias=True)
        self.dflare_norm = RMSNorm(H, c.rms_eps)

    def step(self, state, prev, z, f):
        """One RNN step -> (new state, latent). state [N,r], prev [N] ids, z [N,H] draft row, f [N,H]."""
        r = self.rank
        dt = z.dtype
        g = self.rnn_proj(torch.cat([state.to(dt), self.markov_w1(prev).to(dt), z, f.to(dt)], -1)).float()
        gate = torch.sigmoid(g[..., :r])
        state = gate * state.float() + (1 - gate) * torch.tanh(g[..., r:2 * r])
        return state, torch.tanh(g[..., 2 * r:])


class DSpark(DSparkTrunk, nn.Module):
    """The shipped DSpark drafter (mtp.safetensors), greedy block proposal."""

    def __init__(self, cfg: DrafterConfig):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.build_trunk(cfg, embed_norm_persistent=False)
        self.markov_head = MarkovHead(cfg)
        self.unembed = None          # frozen target lm head [V, H]; not in state_dict
        self.record_logits = False   # keep per-step logits in the output (tests)

    def set_target(self, embed, unembed, embed_norm):
        c = self.cfg
        assert embed.shape == (c.vocab_size, c.hidden) and unembed.shape == (c.vocab_size, c.hidden)
        self.embed = embed.detach().requires_grad_(False)
        self.unembed = unembed.detach().requires_grad_(False)
        self.set_embed_norm(embed_norm)

    def _logits(self, x):
        c = self.cfg
        lg = F.linear(x.to(self.unembed.dtype), self.unembed).float()
        if c.logit_softcap:
            lg = c.logit_softcap * torch.tanh(lg / c.logit_softcap)
        unp = c.unpadded_vocab_size or c.vocab_size
        if unp < c.vocab_size:
            lg[..., unp:] = float("-inf")
        return lg

    def markov_context(self, feats, doc, anchors):
        """f = dflare_norm(mix(alpha_last, taps of row p-1)), zero when p has no same-doc row before it."""
        c = self.cfg
        B, L, _ = feats.shape
        taps = feats.view(B, L, c.n_taps, c.target_hidden)
        last = (anchors - 1).clamp(min=0)
        rows = taps.gather(1, last[:, :, None, None].expand(-1, -1, c.n_taps, c.target_hidden))
        alpha = torch.softmax(self.fuse_weight.float(), -1)[-1]
        f = self.markov_head.dflare_norm(mix_taps(rows, alpha))
        ok = (anchors > 0) & (doc.gather(1, last) == doc.gather(1, anchors)) & (doc.gather(1, last) >= 0)
        return f * ok[..., None].to(f.dtype)

    @torch.no_grad()
    def forward(self, feats, doc, anchors, tokens):
        z = self.trunk(feats, doc, anchors, tokens)[:, :, 1:]           # draft rows [B,A,K-1,H]
        f = self.markov_context(feats, doc, anchors)
        B, A, S, H = z.shape
        prev = tokens[:, :, 0].reshape(-1).clamp(0, self.cfg.vocab_size - 1)
        zf, ff = z.reshape(B * A, S, H), f.reshape(B * A, H)
        state = zf.new_zeros(B * A, self.markov_head.rank, dtype=torch.float32)
        ids, base_ids, logs = [], [], []
        for k in range(S):
            state, latent = self.markov_head.step(state, prev, zf[:, k], ff)
            hb = self.markov_head.hidden_out(latent.to(zf.dtype))
            lg = self._logits(zf[:, k].float() + hb.float())                # = unembed z + unembed hidden_out(latent)
            prev = lg.argmax(-1)
            ids.append(prev)
            base_ids.append(self._logits(zf[:, k]).argmax(-1))
            if self.record_logits:
                logs.append(lg)
        out = {"z": z, "drafts": torch.stack(ids, -1).view(B, A, S),
               "alt_drafts": {"no_markov": torch.stack(base_ids, -1).view(B, A, S)}}
        if self.record_logits:
            out["step_logits"] = torch.stack(logs, 1).view(B, A, S, -1)
        return out

    @torch.no_grad()
    def draft(self, out, tokens):
        return out["drafts"]


# --- DSpark-seeded DFlash2-W -----------------------------------------------------------
class DSparkW(DSparkTrunk, Drafter):
    """DSpark trunk + Wavefront rank-r masked base readout (+ optional refine / selector).
    Reuses Drafter's readout, loss and draft code paths."""

    def __init__(self, cfg: DrafterConfig):
        nn.Module.__init__(self)
        c = self.cfg = cfg
        assert not c.conv, "DSpark layers have no DFlash2 conv"
        self.build_trunk(c, embed_norm_persistent=True)
        self.w_z = nn.Linear(c.hidden, c.base_rank, bias=False)
        nn.init.orthogonal_(self.w_z.weight)
        self.w_base = nn.Linear(c.base_rank, c.draft_vocab, bias=False)
        nn.init.normal_(self.w_base.weight, std=1.0 / math.sqrt(c.base_rank))
        self.refine = Refiner(c) if c.refine else None
        self.selector = Selector(c) if c.selector else None
        self.register_buffer("d2t", torch.arange(c.draft_vocab, dtype=torch.long))
        t2d = torch.full((c.vocab_size,), -1, dtype=torch.long)
        t2d[: c.draft_vocab] = torch.arange(c.draft_vocab)
        self.register_buffer("t2d", t2d)

    @torch.no_grad()
    def load_svd_init(self, path, wz_init="pinv"):
        """W_base := U_r S_r of unembed[d2t]; W_z := V_r^T (no projection: hidden == target width),
        so W_base W_z z = rank-r unembed[d2t] z, DSpark's base logits restricted to the draft vocab."""
        from safetensors.torch import load_file
        t = load_file(path)
        self.set_vocab(t["d2t"])
        self.w_base.weight.copy_(t["w_base"])
        if wz_init == "pinv":
            self.w_z.weight.copy_(t["v_r"].float().T)
        elif wz_init != "orth":
            raise ValueError(wz_init)

    def trunk_parameters(self):
        skip = ("w_z.", "w_base.", "refine.", "selector.")
        return [p for n, p in self.named_parameters() if not n.startswith(skip)]


# --- mtp.safetensors I/O ------------------------------------------------------------------
def normalize_mtp_key(k):
    for pre in ("model.", "mtp."):
        if k.startswith(pre) and not k.startswith(("layers.", "markov_head.")):
            k = k[len(pre):]
    if k == "markov_head.markov_w1":
        k += ".weight"
    return k


def mtp_path(path):
    return os.path.join(path, MTP_FILENAME) if os.path.isdir(path) else path


def mtp_header(path):
    """{normalized name: (orig name, shape, dtype)} from the safetensors header only."""
    from safetensors import safe_open
    out = {}
    with safe_open(mtp_path(path), "pt") as f:
        for k in f.keys():
            s = f.get_slice(k)
            out[normalize_mtp_key(k)] = (k, tuple(s.get_shape()), s.get_dtype())
    return out


def map_mtp(model, header):
    """Match mtp tensor names to model state. Returns dict(mapped, dropped, missing, shape_mismatch)."""
    sd = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    trunk_only = isinstance(model, DSparkW)
    mapped, dropped, bad = {}, [], []
    for k, (orig, shape, _) in header.items():
        if k in sd:
            (mapped.__setitem__(orig, k) if sd[k] == shape else bad.append((orig, shape, sd[k])))
        elif trunk_only and k.startswith("markov_head."):
            dropped.append(orig)
        else:
            bad.append((orig, shape, None))
    want = [k for k in sd if not k.startswith(("w_z.", "w_base.", "refine.", "selector.")) and k not in
            ("d2t", "t2d", "embed_norm_w")]
    missing = [k for k in want if k not in mapped.values()]
    return {"mapped": mapped, "dropped": dropped, "missing": missing, "shape_mismatch": bad}


@torch.no_grad()
def load_mtp(model, path):
    """Load mtp.safetensors into a DSpark (all tensors) or DSparkW (trunk; Markov head dropped)."""
    from safetensors import safe_open
    m = map_mtp(model, mtp_header(path))
    if m["missing"] or m["shape_mismatch"]:
        raise ValueError(f"mtp census failed: missing={m['missing']} mismatch={m['shape_mismatch']}")
    sd = model.state_dict()
    with safe_open(mtp_path(path), "pt") as f:
        for orig, k in m["mapped"].items():
            sd[k].copy_(f.get_tensor(orig).to(sd[k].dtype))
    return m


def load_dspark(mtp, target, device="cpu", dtype=torch.bfloat16, cfg=None, names=None):
    """Shipped DSpark ready to propose: config from the target's config.json, mtp weights, target
    embed / unembed / embed_norm. names: optional {"embed":..,"lm_head":..,"embed_norm":..}."""
    from target_io import load_target_tensor
    names = names or {}
    cfg = cfg or dspark_config(target, arch="dspark")
    m = DSpark(cfg)
    load_mtp(m, mtp)
    V, H = cfg.vocab_size, cfg.hidden
    emb, _ = load_target_tensor(target, "embed", names.get("embed"), expect_shape=(V, H))
    head, _ = load_target_tensor(target, "lm_head", names.get("lm_head"), expect_shape=(V, H))
    en, _ = load_target_tensor(target, "embed_norm", names.get("embed_norm"), expect_shape=(H,))
    m.set_target(emb.to(device, dtype), head.to(device, dtype), en.float())
    return m.to(device, dtype).eval()


# --- reports ------------------------------------------------------------------------------
def param_report(cfg=None, arch="dspark_w"):
    cfg = cfg or dspark_config(arch=arch)
    with torch.device("meta"):
        m = DSparkW(cfg) if arch == "dspark_w" else DSpark(cfg)
    r = {"layers": sum(p.numel() for p in m.layers.parameters()),
         "ctx projections (in layers)": sum(p.numel() for n, p in m.layers.named_parameters() if "_ctx" in n),
         "fuse/mask/norm": m.fuse_weight.numel() + m.mask_embed.numel() + m.norm.weight.numel()}
    if arch == "dspark_w":
        r.update(w_z=m.w_z.weight.numel(), w_base=m.w_base.weight.numel(),
                 refine=sum(p.numel() for p in m.refine.parameters()) if m.refine else 0,
                 selector=sum(p.numel() for p in m.selector.parameters()) if m.selector else 0)
    else:
        r["markov_head"] = sum(p.numel() for p in m.markov_head.parameters())
    r["total"] = sum(p.numel() for p in m.parameters())
    r["linear_weights"] = sum(mod.weight.numel() for mod in m.modules() if isinstance(mod, nn.Linear))
    return r


def memory_report(cfg=None, batch=2, seg_len=4096, anchors=64, embed_on_gpu=True):
    """Rough DSparkW training memory (bytes): fp32 master + AdamW, bf16 autocast, grad checkpointing."""
    cfg = cfg or dspark_config()
    P = param_report(cfg)["total"]
    K, L, H, T = cfg.block_size, seg_len, cfg.hidden, cfg.n_taps
    Q, Skv = anchors * K, seg_len + anchors * K
    states = P * 16
    taps = batch * L * T * H * (1 + 2)                                   # fp8 batch + bf16 feats
    layer_ckpt = cfg.layers * batch * Q * H * 2
    one_layer = batch * (L * H * (2 + 4 + 2 * 2)                          # mix (bf16), rmsnorm fp32, ctx k/v in
                         + 2 * cfg.heads * Skv * cfg.head_dim * 2 * 2     # repeated k/v + grads
                         + cfg.heads * Q * Skv * 4                        # scores (math fallback worst case)
                         + Q * (cfg.intermediate * 3 + H * 8) * 2)
    logits = batch * anchors * (K - 1) * cfg.draft_vocab * 4 * 4
    emb = cfg.vocab_size * H * 2 if embed_on_gpu else 0
    parts = dict(param_and_adam_states=states, taps=taps, layer_ckpt=layer_ckpt, one_layer_recompute=one_layer,
                 logits=logits, frozen_embedding=emb, cuda_context=600 * 2**20)
    parts["total"] = sum(parts.values())
    return parts


if __name__ == "__main__":
    gib = lambda b: round(b / 2**30, 2)
    for arch in ("dspark", "dspark_w"):
        rep = param_report(arch=arch)
        print(arch, json.dumps({k: f"{v/1e6:.2f}M" for k, v in rep.items()}))
    print("dspark_w train memory (batch 2, seg 4096, 64 anchors, embed on GPU):",
          {k: gib(v) for k, v in memory_report().items()})
    print("dspark_w train memory (batch 4):", {k: gib(v) for k, v in memory_report(batch=4).items()})
