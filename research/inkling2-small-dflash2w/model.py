"""DFlash2-W drafter for Inkling-2-Small.

Trunk: DFlash2 block drafter (qwen3-style layers, non-causal attention over
[target context features | block], two-tap dynamic causal conv around every
sublayer). Readout: Wavefront rank-r low-rank base U_k = W_base W_z h_k over a
masked draft vocabulary, optional chain-aware refinement head, optional DFlash2
top-k candidate selector.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class DrafterConfig:
    target_hidden: int = 4608
    target_layer_ids: list = field(default_factory=lambda: [5, 23, 41, 48])
    vocab_size: int = 201024
    draft_vocab: int = 32768
    hidden: int = 2304
    layers: int = 5
    intermediate: int = 6912
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    sliding_window: int = 2048          # over [context rows + block]
    block_size: int = 8                 # anchor + 7 drafted slots
    mask_token_id: int = 200056
    rms_eps: float = 1e-6
    rope_theta: float = 10000.0
    logit_softcap: float = 30.0         # as DFlash2 final_logit_softcapping; 0 disables
    base_rank: int = 512
    conv: bool = True
    conv_group: int = 16
    refine: bool = False
    refine_rank: int = 256
    refine_heads: int = 8
    refine_head_dim: int = 64
    refine_passes: int = 2
    selector: bool = False
    selector_top_k: int = 16
    selector_rank: int = 256
    # --- architecture switch: "dflash2w" (Drafter above), "dspark_w" (DSpark trunk + Wavefront
    # readout, dspark.DSparkW) or "dspark" (the shipped DSpark with its Markov head, dspark.DSpark)
    arch: str = "dflash2w"
    local_layer_ids: list = None        # DSpark: sliding-window layers (the others are "global")
    global_ctx: int = 0                 # DSpark global layers: context rows seen (0 = same window as local, as oMLX)
    markov_rank: int = 256              # shipped DSpark only
    unpadded_vocab_size: int = 0        # shipped DSpark only (0 = vocab_size); ids above are never proposed

    @property
    def n_taps(self):
        return len(self.target_layer_ids)

    @property
    def ctx_window(self):
        """Context rows before the anchor a block attends to. DFlash: window covers context + block.
        DSpark (oMLX ring): the newest sliding_window - 1 committed rows."""
        if self.arch.startswith("dspark"):
            return self.sliding_window - 1
        return self.sliding_window - self.block_size

    @property
    def max_ctx_window(self):
        """Context rows the data must provide in front of each anchor."""
        return max(self.ctx_window, self.global_ctx or 0)

    @property
    def min_context(self):
        """DSpark's Markov head reads the newest context row, so anchors need one."""
        return 1 if self.arch.startswith("dspark") else 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def rope(pos, dim, theta):
    """pos [B,T] -> (cos, sin) [B,T,1,dim] (rotate-half convention)."""
    inv = 1.0 / theta ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim)
    f = pos.float()[..., None] * inv
    e = torch.cat([f, f], -1)
    return e.cos()[:, :, None], e.sin()[:, :, None]


def apply_rope(x, cs):
    cos, sin = cs
    x1, x2 = x.chunk(2, -1)
    return (x.float() * cos + torch.cat([-x2, x1], -1).float() * sin).to(x.dtype)


class DynConv2Tap(nn.Module):
    """Conv(x)_t = k_{t,0} * x_t + k_{t,1} * x_{t-1} inside each block (stateless,
    slot 0 sees zeros). k = learned base kernel + correction from x_t, one
    correction shared by every "group" consecutive channels. Identity at init."""

    def __init__(self, d, group):
        super().__init__()
        assert d % group == 0
        self.g = group
        self.base = nn.Parameter(torch.stack([torch.ones(d), torch.zeros(d)]))
        self.corr = nn.Linear(d, 2 * d // group, bias=False)
        nn.init.zeros_(self.corr.weight)

    def forward(self, x, K):
        B, T, d = x.shape
        k = self.base.to(x.dtype) + self.corr(x).view(B, T, 2, d // self.g).repeat_interleave(self.g, -1)
        prev = F.pad(x.view(B, T // K, K, d), (0, 0, 1, 0))[:, :, :K].reshape(B, T, d)
        return k[:, :, 0] * x + k[:, :, 1] * prev


class Attention(nn.Module):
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

    def forward(self, x, ctx, rq, rk, mask):
        c = self.c
        B, T, _ = x.shape
        S = ctx.shape[1] + T
        q = apply_rope(self.q_norm(self.q_proj(x).view(B, T, c.heads, c.head_dim)), rq)
        kv = torch.cat([ctx.to(x.dtype), x], 1)  # DFlash: context rows share this layer's k/v projections
        k = apply_rope(self.k_norm(self.k_proj(kv).view(B, S, c.kv_heads, c.head_dim)), rk)
        v = self.v_proj(kv).view(B, S, c.kv_heads, c.head_dim)
        rep = c.heads // c.kv_heads
        k, v = (t.transpose(1, 2).repeat_interleave(rep, 1) for t in (k, v))
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=mask)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, -1))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        H = c.hidden
        self.ln1, self.ln2 = RMSNorm(H, c.rms_eps), RMSNorm(H, c.rms_eps)
        self.attn = Attention(c)
        self.gate = nn.Linear(H, c.intermediate, bias=False)
        self.up = nn.Linear(H, c.intermediate, bias=False)
        self.down = nn.Linear(c.intermediate, H, bias=False)
        self.convs = nn.ModuleList(DynConv2Tap(H, c.conv_group) for _ in range(4)) if c.conv else None

    def forward(self, h, ctx, rq, rk, mask, K):
        cv = (lambda i, x: self.convs[i](x, K)) if self.convs is not None else (lambda i, x: x)
        h = h + cv(1, self.attn(cv(0, self.ln1(h)), ctx, rq, rk, mask))
        x = cv(2, self.ln2(h))
        return h + cv(3, self.down(F.silu(self.gate(x)) * self.up(x)))


def block_mask(doc, anchors, K, ctx_window):
    """Bool mask [B,1,A*K,L+A*K]: block of anchor p sees context rows j with
    p-ctx_window <= j < p in the same document, and all K slots of its own block."""
    B, L = doc.shape
    A = anchors.shape[1]
    j = torch.arange(L, device=doc.device)
    p = anchors[:, :, None]
    dp = doc.gather(1, anchors)[:, :, None]
    ctx_ok = (j < p) & (j >= p - ctx_window) & (doc[:, None] == dp) & (doc[:, None] >= 0)
    blk = torch.eye(A, dtype=torch.bool, device=doc.device)[None, :, None, :, None].expand(B, A, K, A, K)
    m = torch.cat([ctx_ok[:, :, None].expand(B, A, K, L), blk.reshape(B, A, K, A * K)], -1)
    return m.reshape(B, 1, A * K, L + A * K)


class Refiner(nn.Module):
    """Wavefront chain-aware refinement (Eq.5-10): c_k = W_1[x_{k-1}],
    u = silu(W_in[c;z]), causal slot attention with slot RoPE, MLP,
    logits = U_k + W_2 RMSNorm(u). W_2 zero-init so pass 1 starts at U."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.refine_heads * c.refine_head_dim
        self.w1 = nn.Embedding(c.draft_vocab + 1, c.refine_rank)  # +1: anchor outside draft vocab
        nn.init.normal_(self.w1.weight, std=0.02)
        self.w_in = nn.Linear(c.refine_rank + c.hidden, d, bias=False)
        self.ln_a, self.ln_m, self.out_norm = RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)
        self.w2 = nn.Linear(d, c.draft_vocab, bias=False)
        nn.init.zeros_(self.w2.weight)

    def forward(self, z, prev, U):
        c = self.c
        sh = z.shape[:-1]
        S = sh[-1]
        nh, hd = c.refine_heads, c.refine_head_dim
        u = F.silu(self.w_in(torch.cat([self.w1(prev).to(z.dtype), z], -1))).reshape(-1, S, nh * hd)
        N = u.shape[0]
        q, k, v = self.qkv(self.ln_a(u)).view(N, S, 3, nh, hd).unbind(2)
        cs = rope(torch.arange(S, device=z.device)[None], hd, c.rope_theta)
        q, k = apply_rope(q, cs), apply_rope(k, cs)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        u = u + self.o(a.transpose(1, 2).reshape(N, S, nh * hd))
        u = u + self.down(F.silu(self.up(self.ln_m(u))))
        return U + self.w2(self.out_norm(u)).float().view(*sh, -1)


class Selector(nn.Module):
    """DFlash2 candidate selector: S_t(a,b) = U_t(b) + <A(a) * H(h_t), B(b)>
    over the top-k candidates b of slot t given predecessor a."""

    def __init__(self, c):
        super().__init__()
        self.k = c.selector_top_k
        self.a = nn.Embedding(c.draft_vocab + 1, c.selector_rank)
        self.b = nn.Embedding(c.draft_vocab, c.selector_rank)
        for e in (self.a, self.b):
            nn.init.normal_(e.weight, std=0.02)
        self.gate = nn.Linear(c.hidden, c.selector_rank, bias=False)

    def scores(self, z, U, prev, cands):
        g = self.a(prev).float() * self.gate(z.to(self.gate.weight.dtype)).float()
        return U.gather(-1, cands) + (g[..., None, :] * self.b(cands).float()).sum(-1)


class Drafter(nn.Module):
    def __init__(self, cfg: DrafterConfig):
        super().__init__()
        c = self.cfg = cfg
        self.fc = nn.Linear(c.n_taps * c.target_hidden, c.hidden, bias=False)
        self.hidden_norm = RMSNorm(c.hidden, c.rms_eps)
        self.proj = nn.Linear(c.target_hidden, c.hidden, bias=False)   # frozen target embedding -> drafter width
        nn.init.orthogonal_(self.proj.weight)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.hidden, c.rms_eps)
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
        self.embed = None   # frozen target embedding [V, target_hidden]; not a parameter, not in state_dict
        self.grad_ckpt = False

    # --- setup -------------------------------------------------------------
    def set_embedding(self, emb):
        assert emb.shape == (self.cfg.vocab_size, self.cfg.target_hidden), emb.shape
        self.embed = emb.detach().requires_grad_(False)

    def set_vocab(self, d2t):
        d2t = torch.as_tensor(d2t, dtype=torch.long, device=self.d2t.device)
        assert d2t.numel() == self.cfg.draft_vocab and d2t.unique().numel() == d2t.numel()
        self.d2t.copy_(d2t)
        self.t2d.fill_(-1)
        self.t2d[d2t] = torch.arange(d2t.numel(), device=d2t.device)

    @torch.no_grad()
    def load_svd_init(self, path, wz_init="pinv"):
        """W_base := U_r S_r of the masked lm_head. W_z := V_r^T P with P = pinv(proj)
        (maps drafter width back to target width; proj is orthogonal at init so
        P = proj^T), or keep the random orthogonal W_z (wz_init='orth')."""
        from safetensors.torch import load_file
        t = load_file(path)
        self.set_vocab(t["d2t"])
        self.w_base.weight.copy_(t["w_base"])
        if wz_init == "pinv":
            P = torch.linalg.pinv(self.proj.weight.float())         # [target_hidden, hidden]
            self.w_z.weight.copy_(t["v_r"].float().T @ P)
        elif wz_init != "orth":
            raise ValueError(wz_init)

    def to_draft(self, tid):
        d = self.t2d[tid]
        return torch.where(d < 0, torch.full_like(d, self.cfg.draft_vocab), d)

    def cap(self, x):
        sc = self.cfg.logit_softcap
        return sc * torch.tanh(x / sc) if sc else x

    # --- forward -----------------------------------------------------------
    def trunk(self, feats, doc, anchors, tokens):
        """feats [B,L,n_taps*Ht] context features, doc [B,L] (-1 = pad), anchors [B,A]
        (row index of the anchor token in the segment), tokens [B,A,K] (anchor, masks).
        Returns final-normed hidden [B,A,K,H]."""
        c = self.cfg
        B, L, _ = feats.shape
        A, K = tokens.shape[1:]
        dev = feats.device
        wdt = self.fc.weight.dtype
        ctx = self.hidden_norm(self.fc(feats.to(wdt)))
        e = F.embedding(tokens.to(self.embed.device), self.embed).to(dev, wdt)
        h = self.proj(e).reshape(B, A * K, c.hidden)
        pos_b = (anchors[:, :, None] + torch.arange(K, device=dev)).reshape(B, A * K)
        pos_c = torch.arange(L, device=dev)[None].expand(B, L)
        rq = rope(pos_b, c.head_dim, c.rope_theta)
        rk = rope(torch.cat([pos_c, pos_b], 1), c.head_dim, c.rope_theta)
        mask = block_mask(doc, anchors, K, c.ctx_window)
        for layer in self.layers:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                h = checkpoint(layer, h, ctx, rq, rk, mask, K, use_reentrant=False)
            else:
                h = layer(h, ctx, rq, rk, mask, K)
        return self.norm(h).view(B, A, K, c.hidden)

    def forward(self, feats, doc, anchors, tokens):
        z = self.trunk(feats, doc, anchors, tokens)[:, :, 1:]      # slots 1..K-1
        U = self.w_base(self.w_z(z)).float()                       # raw base logits [B,A,K-1,Vd]
        out = {"z": z, "U": U, "base": self.cap(U)}
        if self.refine is not None:
            prev0 = self.to_draft(tokens[:, :, :1])
            x = U.argmax(-1)                                       # seed x^(0) = argmax U
            raws = []
            for _ in range(self.cfg.refine_passes):
                raw = self.refine(z, torch.cat([prev0, x[..., :-1]], -1), U)
                raws.append(raw)
                x = raw.argmax(-1)
            out["refined_raw"] = raws
        return out

    def final_raw(self, out):
        return out["refined_raw"][-1] if "refined_raw" in out else out["U"]

    @torch.no_grad()
    def draft(self, out, tokens):
        """Greedy draft target ids [B,A,K-1]."""
        raw = self.final_raw(out)
        if self.selector is None:
            d = raw.argmax(-1)
        else:
            cands = raw.topk(self.selector.k, -1).indices
            prev, ds = self.to_draft(tokens[:, :, 0]), []
            for t in range(raw.shape[2]):
                sc = self.selector.scores(out["z"][:, :, t], raw[:, :, t], prev, cands[:, :, t])
                prev = cands[:, :, t].gather(-1, sc.argmax(-1, keepdim=True)).squeeze(-1)
                ds.append(prev)
            d = torch.stack(ds, -1)
        return self.d2t[d]


def build_model(cfg: DrafterConfig):
    """Drafter for cfg.arch."""
    if cfg.arch == "dflash2w":
        return Drafter(cfg)
    import dspark
    if cfg.arch == "dspark_w":
        return dspark.DSparkW(cfg)
    if cfg.arch == "dspark":
        return dspark.DSpark(cfg)
    raise ValueError(f"unknown arch {cfg.arch!r}")


# --- loss ---------------------------------------------------------------------
def slot_loss(logits, y, soft_ids=None, soft_p=None, has_soft=None):
    """Wavefront Eq.11 per row. logits [N,Vd] (capped), y [N] draft ids (in mask).
    With soft targets: 0.1*CE + 0.9*L1(softmax, p) where the probability mass
    outside the given top-k (and outside the draft vocab) is lumped into one tail bucket."""
    lp = logits.float().log_softmax(-1)
    ce = -lp.gather(-1, y[:, None]).squeeze(-1)
    if soft_ids is None:
        return ce
    Vd = logits.shape[-1]
    inm = soft_ids < Vd
    qk = lp.gather(-1, soft_ids.clamp(max=Vd - 1)).exp() * inm
    pk = soft_p.float() * inm
    l1 = (qk - pk).abs().sum(-1) + (pk.sum(-1) - qk.sum(-1)).abs()
    return torch.where(has_soft, 0.1 * ce + 0.9 * l1, ce)


def compute_loss(model, out, batch, alpha=1.0, sel_weight=1.0):
    c = model.cfg
    Vd, S = c.draft_vocab, c.block_size - 1
    y = model.to_draft(batch["labels"])                              # [B,A,S]
    valid = batch["anchor_valid"][..., None].expand_as(y)
    inm = y < Vd
    rows = valid & inm
    w = torch.exp(-torch.arange(S, device=y.device, dtype=torch.float32) / 4.0).expand_as(y)[rows]
    wsum = w.sum().clamp(min=1e-6)
    yr = y[rows]
    soft = None
    if "topk_ids" in batch:
        soft = (model.to_draft(batch["topk_ids"])[rows], batch["topk_p"][rows],
                batch["has_soft"][..., None].expand_as(y)[rows])

    def L(lg):
        per = slot_loss(lg[rows], yr, *soft) if soft else slot_loss(lg[rows], yr)
        return (per * w).sum() / wsum

    m = {}
    base = L(out["base"])
    if "refined_raw" in out:
        ref = torch.stack([L(model.cap(r)) for r in out["refined_raw"]]).mean()
        loss = ref + alpha * base
        m["loss_refined"] = ref.item()
    else:
        loss = base
    m["loss_base"] = base.item()
    if model.selector is not None:
        raw = model.final_raw(out)
        prev = torch.cat([model.to_draft(batch["tokens"][:, :, :1]), y[..., :-1]], -1)
        cands = raw.detach().topk(model.selector.k, -1).indices[rows]
        hit = cands == yr[:, None]
        cands[:, -1] = torch.where(hit.any(-1), cands[:, -1], yr)    # teacher-force the label into the set
        tgt = (cands == yr[:, None]).float().argmax(-1)
        sc = model.cap(model.selector.scores(out["z"][rows], raw[rows], prev[rows], cands))
        sl = (F.cross_entropy(sc, tgt, reduction="none") * w).sum() / wsum
        loss = loss + sel_weight * sl
        m["loss_selector"] = sl.item()
    with torch.no_grad():
        pred = model.final_raw(out).argmax(-1)
        nv = valid.sum().clamp(min=1)
        m["oom_rate"] = ((valid & ~inm).sum() / nv).item()
        m["top1"] = ((pred == y) & rows).sum().item() / max(rows.sum().item(), 1)
    m["loss"] = loss.item()
    return loss, m


def acceptance(draft_ids, labels, chain_ok, valid):
    """Teacher-forced acceptance length per anchor = 1 (bonus) + accepted prefix.
    Slot k counts only if slots 1..k match and the data followed the greedy chain
    for slots 1..k-1 (else later labels were computed on a different prefix)."""
    m = (draft_ids == labels).long()
    gate = torch.cat([torch.ones_like(chain_ok[..., :1]), chain_ok[..., :-1]], -1).long()
    acc = torch.cumprod(m * torch.cumprod(gate, -1), -1)
    al = 1 + acc.sum(-1)
    return al[valid].float(), acc[valid].float()


# --- size report --------------------------------------------------------------
def param_report(cfg=None):
    cfg = cfg or DrafterConfig()
    with torch.device("meta"):
        m = Drafter(cfg)
    groups = {"fc (taps->hidden)": m.fc, "embed proj": m.proj, "layers": m.layers, "w_z": m.w_z, "w_base": m.w_base,
              "refine": m.refine, "selector": m.selector}
    r = {k: sum(p.numel() for p in v.parameters()) if v is not None else 0 for k, v in groups.items()}
    r["conv (incl. in layers)"] = sum(p.numel() for n, p in m.layers.named_parameters() if "convs" in n)
    r["norms (rest)"] = sum(p.numel() for p in m.hidden_norm.parameters()) + sum(p.numel() for p in m.norm.parameters())
    total = sum(p.numel() for p in m.parameters())
    lin = sum(mod.weight.numel() for mod in m.modules() if isinstance(mod, nn.Linear))
    r.update(total=total, linear_weights=lin, frozen_target_embedding=cfg.vocab_size * cfg.target_hidden)
    return r


def memory_report(cfg=None, batch=2, seg_len=4096, anchors=64, embed_on_gpu=False):
    """Rough training memory (bytes) with fp32 master weights + AdamW, bf16 autocast, grad checkpointing."""
    cfg = cfg or DrafterConfig()
    P = param_report(cfg)["total"]
    K, L, H, Ht = cfg.block_size, seg_len, cfg.hidden, cfg.target_hidden
    Q, Skv = anchors * K, seg_len + anchors * K
    states = P * 16                                            # w + grad + exp_avg + exp_avg_sq (fp32)
    taps = batch * L * cfg.n_taps * Ht * (1 + 2)               # fp8 batch + bf16 dequant
    ctx = batch * L * H * 2 * 3                                # fc out, hidden_norm out, saved fc input grad path
    layer_ckpt = cfg.layers * batch * Q * H * 2                # checkpointed layer inputs
    one_layer = batch * (2 * cfg.heads * Skv * cfg.head_dim * 2 * 2      # repeated k/v + grads
                         + cfg.heads * Q * Skv * 4                       # attention probs (math fallback worst case)
                         + Q * (cfg.intermediate * 3 + H * 8) * 2
                         + 2 * Skv * cfg.kv_heads * cfg.head_dim * 2 * 2)
    rows = batch * anchors * (K - 1)
    logits = rows * cfg.draft_vocab * 4 * 4                    # fp32 logits, log-softmax, grads
    emb = cfg.vocab_size * Ht * 2 if embed_on_gpu else 0
    parts = dict(param_and_adam_states=states, taps=taps, ctx=ctx, layer_ckpt=layer_ckpt, one_layer_recompute=one_layer,
                 logits=logits, frozen_embedding=emb, cuda_context=600 * 2**20)
    parts["total"] = sum(parts.values())
    return parts


if __name__ == "__main__":
    import json
    cfg = DrafterConfig()
    gib = lambda b: round(b / 2**30, 2)
    rep = param_report(cfg)
    print(json.dumps({k: f"{v/1e6:.2f}M" for k, v in rep.items()}, indent=1))
    print("bf16 drafter weights GiB:", gib(rep["total"] * 2))
    print("NVFP4 export GiB (linear weights 0.5625 B/param, rest bf16):",
          gib(rep["linear_weights"] * 0.5625 + (rep["total"] - rep["linear_weights"]) * 2))
    for emb in (False, True):
        mem = memory_report(cfg, embed_on_gpu=emb)
        print(f"train memory (batch 2, seg 4096, 64 anchors, embed_on_gpu={emb}):",
              {k: gib(v) for k, v in mem.items()})
    for flag in ("refine", "selector"):
        c2 = DrafterConfig(**{flag: True})
        print(flag, "on: total params", f"{param_report(c2)['total']/1e6:.2f}M")
