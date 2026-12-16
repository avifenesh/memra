"""Export a deterministic Qwen4 Tether v4 CPU reference, independent of Memra."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(path)


def portable_features(weights, wide, embedding, ple, kv, states, save):
    """Single-anchor, eight-slot CPU equations. Requires only the public weights."""
    def linear(x, name):
        return F.linear(x, weights[name + ".weight"].float())

    def norm(x, name):
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return x * (1 + weights[name + ".weight"].float())

    def conv(x, name, body):
        coeff = linear(x, name + ".kernel_projection").reshape(8, 2, 2, 128)
        taps = coeff.repeat_interleave(16, -1) + weights[name + ".base_kernel"].float()

        def mix(z, half):
            return z * taps[:, half, 0] + F.pad(z[:-1], (0, 0, 1, 0)) * taps[:, half, 1]

        return mix(body(mix(x, 0)), 1)

    hc = norm(wide.reshape(4, 2048), "hc_norm").reshape(1, -1)
    value, context = linear(hc, "hc_proj").chunk(2, -1)
    token = linear(norm(embedding.view(1, -1), "enorm"), "tok_in_proj")
    lookup = linear(norm(ple.view(1, -1), "ple_in_norm"), "ple_in_proj")
    h = (value * weights["slot_hc_gate"]
         + F.silu(context + weights["slot_ctx_bias"]) * weights["slot_ctx_scale"]
         + token * weights["slot_bonus_gate"] + weights["slot_embeddings"]
         + lookup * weights["slot_ple_gate"])
    length = kv[0][0].shape[2]
    pos = torch.arange(length)
    visible = (pos < 16) | (pos >= length - 1008)
    inv = 1 / (10_000_000.0 ** (torch.arange(0, 64, 2).float() / 64))
    theta = (length - 1 + torch.arange(8))[:, None] * inv
    for i, ((keys, values), state) in enumerate(zip(kv, states)):
        layer = f"layers.{i}."
        ctx = layer + "ctx_attn."
        q = linear(norm(h, ctx + "pre_norm"), ctx + "q_proj").view(8, 8, 256)
        q = norm(q, ctx + "q_norm").transpose(0, 1)
        a, b, tail = q.split([32, 32, 192], -1)
        q = torch.cat([a * theta.cos() - b * theta.sin(), b * theta.cos() + a * theta.sin(), tail], -1)
        scores = q.reshape(2, 32, 256) @ keys[0].transpose(-1, -2) / 16
        probs = scores.masked_fill(~visible, -torch.inf).softmax(-1)
        y = (probs @ values[0]).view(8, 8, 256).transpose(0, 1).reshape(8, -1)
        h = h + linear(y, ctx + "o_proj") * weights[ctx + "gate"].float().tanh()

        g = layer + "gdn_attn."
        x = norm(h, g + "pre_norm")
        q = linear(x, g + "q_proj").view(8, 16, 128)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * (128 ** -0.5)
        y = torch.einsum("hvk,thk->thv", state[0], q.repeat_interleave(2, 1))
        z = F.silu(linear(x, g + "z_proj") + weights[g + "z_bias"])
        y = norm(y, g + "head_norm") * z.unsqueeze(-1)
        h = h + linear(y.flatten(1), g + "o_proj") * weights[g + "gate"].float().tanh()

        attn = layer + "blk_attn."
        mlp = layer + "mlp."

        def causal(x):
            heads = [v.view(1, 8, 16, 128).transpose(1, 2)
                     for v in linear(x, attn + "qkv_proj").chunk(3, -1)]
            y = F.scaled_dot_product_attention(*heads, is_causal=True)
            adjacent = linear(F.pad(x[:-1], (0, 0, 1, 0)), attn + "adj_proj")
            return (linear(y.transpose(1, 2).reshape(8, -1), attn + "o_proj")
                    + adjacent * weights[attn + "adj_gate"].float().tanh())

        def swiglu(x):
            y = F.silu(linear(x, mlp + "gate_proj")) * linear(x, mlp + "up_proj")
            return linear(y, mlp + "down_proj")

        h = h + conv(norm(h, attn + "pre_norm"), layer + "attention_conv", causal)
        h = h + conv(norm(h, mlp + "pre_norm"), layer + "mlp_conv", swiglu)
        save(f"layer{i}", h)
    u = norm(h, "final_norm")
    return u[None, None], norm(linear(u, "out_proj"), "pre_head_norm")[None, None]


def portable_select(weights, u, logits, bonus):
    key = "candidate_selector."
    proj = F.linear(u[0, 0], weights[key + "hidden_projection.weight"].float())
    vals, ids = logits[0].topk(16)
    path = []
    for hidden, unary, candidates in zip(proj, vals, ids):
        left = weights[key + "predecessor_codebook.weight"][bonus].float()
        right = weights[key + "successor_codebook.weight"][candidates].float()
        bonus = candidates[(unary + (left * hidden * right).sum(-1)).argmax()].item()
        path.append(bonus)
    return torch.tensor([path])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("reference", nargs="?", type=Path, help="optional original training reference directory")
    p.add_argument("--capture", type=Path, help="compare against a tether_parity --capture directory")
    a = p.parse_args()
    check(a.checkpoint / "config.json", "b7b418a7e3312b82abdd7658ea2e3990def4bbe8fe97de51f4347ac2530919f3")
    check(a.checkpoint / "model.safetensors", "608e93b278412cdcc1c1660a747bbf073453b16c20d1f4119c6360f7115fdc3e")
    tensors = load_file(a.checkpoint / "model.safetensors")
    if len(tensors) != 143 or any(v.dtype != torch.bfloat16 for v in tensors.values()):
        raise ValueError("unexpected drafter tensors")
    if a.reference:
        check(a.reference / "qwen4_tether.py", "5830d9a9f0b8ccdc7189cf40951e09c82416bb9e22e4b52997dc0cdfad07b102")
        sys.path.insert(0, str(a.reference.resolve()))
        from qwen4_tether import Qwen4TetherConfig, Qwen4TetherModel, compute_qwen4_ple_ngram_ids
        model = Qwen4TetherModel(Qwen4TetherConfig.from_pretrained(a.checkpoint)).eval()
        model.load_state_dict(tensors, strict=True)
    a.out.mkdir()
    torch.manual_seed(40901215)

    def read(name, *shape):
        import numpy as np
        return torch.from_numpy(np.fromfile(a.capture / (name + ".f32"), dtype="<f4").reshape(shape))

    errors = {}

    def save(name, x):
        if not torch.isfinite(x).all():
            raise ValueError(name)
        if a.capture and (name.startswith("layer") or name in ("u", "head")):
            actual = read(name, *x.shape)
            rel = (actual-x).abs().max() / x.abs().max()
            errors[name] = float(rel)
            if not rel <= 1e-5:
                raise ValueError(f"{name}: relative to max {rel}")
        x.float().contiguous().numpy().astype("<f4").tofile(a.out / (name + ".f32"))

    length, slots, bonus = 1067, 8, 314
    anchor = torch.tensor([[length - 1]])
    if a.capture:
        meta = json.loads((a.capture / "input.json").read_text())
        if (meta["length"], meta["slots"], meta["tokens"][1]) != (length, slots, 248044):
            raise ValueError("unexpected retained prefix")
        bonus = meta["tokens"][-1]
        if a.reference:
            rows = compute_qwen4_ple_ngram_ids(*(torch.tensor(x) for x in meta["tokens"]),
                *(torch.tensor(meta[key]) for key in ("multipliers", "sizes", "offsets")))
        else:
            # Both predecessor positions are EOS after the forced segment boundary.
            c, p1, p2 = torch.tensor([bonus, 248044, 248044]) * torch.tensor(meta["multipliers"])
            mixed = torch.stack([c ^ p1, c ^ p1 ^ p2]).repeat_interleave(8)
            rows = mixed.remainder(torch.tensor(meta["sizes"])) + torch.tensor(meta["offsets"])
        if rows.tolist() != meta["rows"]:
            raise ValueError("bonus PLE row mismatch")
        embedding = read("embedding", 1, 1, 2048)
        ple = read("ple", 1, 1, 2048)
        wide = read("wide", 1, 1, 8192)
    else:
        embedding = torch.randn(1, 1, 2048)
        ple = torch.randn_like(embedding)
        wide = torch.randn(1, 1, 8192)
    save("embedding", embedding)
    save("ple", ple)
    save("wide", wide)
    kv, states = [], []
    for i in range(5):
        if a.capture:
            pair = [read(f"{name}{i}", 1, length, 2, 256).transpose(1, 2) for name in ("k", "v")]
            s = read(f"s{i}", 2, 16, 128, 128).transpose(0, 1).reshape(1, 32, 128, 128)
        else:
            pair = torch.randn(2, 1, 2, length, 256)
            s = torch.randn(1, 32, 128, 128)
        kv.append(tuple(pair))
        for name, x in zip(("k", "v"), pair):
            save(f"{name}{i}", x.transpose(1, 2))
        states.append(s)
        # The reference sees adjacent V heads per K. The native target stores
        # all first siblings, then all second siblings (GDN V reorder).
        save(f"s{i}", s.view(16, 2, 128, 128).transpose(0, 1))
    if a.reference:
        for i, layer in enumerate(model.layers):
            layer.register_forward_hook(lambda m, args, out, i=i: save(f"layer{i}", out))
        u, head = model.forward_features(
            embedding, wide, kv, anchor, bonus_ple_emb=ple, gdn_states=states,
            block_size=slots, bool_attn_mask=model.build_window_bool_mask(anchor, length, slots))
    else:
        u, head = portable_features(tensors, wide, embedding, ple, kv, states, save)
    save("u", u)
    save("head", head)
    logits = read("logits", 1, slots, 248320) if a.capture else torch.randn(1, slots, 248320)
    if a.capture and not torch.isneginf(logits[..., 248077:]).all():
        raise ValueError("target failed to mask padding")
    logits[..., 248077:] = -1e6
    save("logits", logits)
    if a.reference:
        path, _ = model.candidate_selector.select_greedy(u[:, 0], logits, torch.tensor([bonus]))
    else:
        path = portable_select(tensors, u, logits, bonus)
    if a.capture:
        if path[0].tolist() != json.loads((a.capture / "path.json").read_text()):
            raise ValueError("live selector mismatch")
    elif not (path != logits.argmax(-1)).any():
        raise ValueError("selector oracle is not discriminating")
    receipt = dict(torch=str(torch.__version__), tensors=len(tensors), length=length,
                   slots=slots, bonus=bonus, path=path[0].tolist(), unary=logits.argmax(-1)[0].tolist(),
                   captured_rel_to_max=errors)
    (a.out / "oracle.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
