"""CPU reference for the first Qwen4 EXL3 recurrent and expert outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import torch
import torch.nn.functional as F
from safetensors import safe_open

from ada_checkpoint import TOKENS, VOCAB, digest
from ada_hc_reference import gate, metrics


def unpack(raw, su, sv, codebook):
    """Unpack circular symbols, then apply both 128-wide Walsh transforms."""
    k, n = len(su), len(sv)
    rate2, rem = divmod(raw.shape[-1], 8)
    if (raw.shape != (k // 16, n // 16, 8 * rate2) or raw.dtype != torch.int16
            or k % 128 or n % 128 or rem or not 2 <= rate2 <= 16):
        raise ValueError("invalid trellis geometry")
    # Follow the MSB-first bitstream in each little-endian word. Gather
    # 16 bits ending at each symbol, wrapping inside each 16x16 tile.
    stream = raw.view(torch.uint8).reshape(k//16, n//16, -1, 4).flip(-1).flatten(2)
    if rate2 == 16:
        states = (stream.roll(1, -1).long() << 8) | stream.long()
    else:
        end = torch.arange(1, 257) * rate2 // 2
        start = (end - 16) % (128 * rate2)
        offset = start // 8
        stream = torch.cat([stream, stream[..., :2]], -1).long()
        triple = (stream[..., offset] << 16) | (stream[..., offset+1] << 8) | stream[..., offset+2]
        states = (triple >> (8 - start % 8)) & 65535
    # [column group, row group, high column, high row, low row]
    tiles = codebook[states].view(k//16, n//16, 8, 4, 2, 2, 2)
    w = tiles.permute(0, 5, 3, 6, 1, 4, 2).reshape(k//128, 128, n//128, 128).float()
    # Match F32 weight formation before optional BF16 rounding. All
    # activation reductions and the recurrence below are float64.
    for axis in (3, 1):
        w = w.transpose(axis, 3).contiguous()
        shape = w.shape
        for stage in range(7):
            left, right = w.view(-1, 2, 1 << stage).unbind(1)
            w = torch.stack((left + right, left - right), 1)
        w = w.view(shape).transpose(axis, 3)
    return w.reshape(k, n) * (su.float()[:, None] * (sv.float()[None, :] / 128))


def recurrent(x, weights, eps):
    def project(name, values=x):
        return values @ weights[name].double()

    qkv = project("in_proj_qkv")
    conv = weights["conv1d.weight"].double().squeeze(1)
    windows = F.pad(qkv, (0, 0, 3, 0)).unfold(0, 4, 1)
    q, k, v = F.silu((windows * conv).sum(-1)).split([2048, 2048, 4096], -1)

    def normalize(t):
        t = t.reshape(-1, 16, 128)
        return (t / (t.square().sum(-1, keepdim=True) + eps).sqrt()).repeat_interleave(2, dim=1)

    q, k = normalize(q) / 128**0.5, normalize(k)
    v = v.reshape(-1, 32, 128)
    beta = project("in_proj_b").sigmoid()
    dt = F.softplus(project("in_proj_a") + weights["dt_bias"].double())
    decay = (-weights["A_log"].double().exp() * dt).exp()
    # Work in trained head order. The key dimension comes first here.
    state = x.new_zeros(32, 128, 128)
    for i in range(len(x)):
        state = state * decay[i, :, None, None]
        update = (v[i] - torch.einsum("hk,hkv->hv", k[i], state)) * beta[i, :, None]
        state += k[i, :, :, None] * update[:, None, :]
    read = torch.einsum("hk,hkv->hv", q[-1], state)
    norm = read / (read.square().mean(-1, keepdim=True) + eps).sqrt()
    gated = norm * weights["norm.weight"].double() * project("in_proj_z")[-1].view_as(norm).sigmoid()
    return project("out_proj", gated.flatten())


def check_experts(load, table, trace, report, predicted):
    # Use each program's *actual* incoming row to exclude upstream residual
    # differences. Routing is recomputed in double, not observed on device.
    prefix = "layers.0.mlp."
    router = load(prefix+"gate.weight").double()
    shared_gate = load(prefix+"shared_expert_gate.weight").double().flatten()
    cache = {}

    def expert(key, x, bf16=False):
        def linear(name, v):
            path = prefix+key+"."+name+"_proj."
            if path not in cache:
                if load(path+"mul1").item() & 0xffffffff != 0x83dcd12d:
                    raise ValueError("unexpected expert codebook")
                cache[path] = unpack(*(load(path+s) for s in ("trellis", "suh", "svh")), table)
            w = cache[path]
            return v @ (w.bfloat16() if bf16 else w).double()
        return linear("down", F.silu(linear("gate", x)) * linear("up", x))

    def evaluate(x, bf16):
        scores, ids = torch.topk(router @ x, 9)
        weights = scores[:8].softmax(0)
        routed = sum(w * expert(f"experts.{i}", x) for w,i in zip(weights, ids[:8].tolist(), strict=True))
        shared = (shared_gate @ x).sigmoid() * expert("shared_expert", x, bf16)
        return ids[:8].tolist(), (scores[7]-scores[8]).item(), routed + shared

    for arm in ("exl", "f32", "bf16"):
        def read(name):
            path = trace/f"{name}.f32" if arm == "exl" else trace/arm/f"probe-{name}-{arm}.bin"
            return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32)
        x = read("mlp_mix").double()
        ids, margin, local = evaluate(x, arm == "bf16")
        # Also run from the original tokens without injecting a captured activation.
        mix = predicted["f32" if arm == "exl" else arm]
        full_ids, _, full = evaluate(mix, arm == "bf16")
        report["expert_reference"][arm] = {
            "top8": ids, "margin_8_9": margin, "output": metrics(read("mlp_out"), local),
            "from_tokens_top8": full_ids, "from_tokens_mix": metrics(x, mix),
            "from_tokens_output": metrics(read("mlp_out"), full),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "codec", "trace", "reference"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rows", type=Path, help="verify the archived capture hashes before replay")
    a = parser.parse_args()
    cfg = json.loads((a.model/"config.json").read_bytes())["text_config"]
    program = json.loads((a.trace/"program.json").read_bytes())
    ref = json.loads((a.reference/"comparison.json").read_bytes())
    if (ref["tokens"] != TOKENS or list(map(int, (a.trace/"input-ids.txt").read_text().split())) != TOKENS
            or digest(a.model/"MANIFEST.sha256") != program["manifest"] or ref["manifest"] != program["manifest"]
            or digest(a.trace/"logits.f32") != program["oracle"] or ref["oracle"] != program["oracle"]
            or program["tf32_override"] is not None or cfg["output_gate_type"] != "sigmoid"
            or cfg["layer_types"][0] != "linear_attention" or cfg["linear_conv_kernel_dim"] != 4
            or (cfg["num_experts"], cfg["num_experts_per_tok"], cfg["hc_count"]) != (256, 8, 4)):
        raise ValueError("wrong checkpoint program or trace")
    if a.rows:
        with a.rows.open() as f:
            rows = {name: sha for sha, name in (line.split() for line in f)}
        required = {"attn_out.f32", "mlp_mix.f32", "mlp_out.f32"}
        required.update(f"{arm}/probe-{key}-{arm}.bin" for arm in ("f32", "bf16")
                        for key in ("entry", "attn_mix", "attn_out", "mlp_mix", "mlp_out", "logits"))
        if any(rows.get(name) != digest(a.trace/name) for name in sorted(required)):
            raise ValueError("missing or altered trace row")
    if digest(a.codec) != "61b006490d62da3aacc7e49463479bf64458e1996b58bff83feacc3018bcdf9d":
        raise ValueError("unexpected embedding codec")
    codec = runpy.run_path(str(a.codec))
    table = codec["mul1_codebook"]("cpu")
    files = json.loads((a.model/"model.safetensors.index.json").read_bytes())["weight_map"]
    hashes = {}

    def load(key):
        name = "model.language_model." + key
        with safe_open(a.model/files[name], framework="pt", device="cpu") as f:
            value = f.get_tensor(name)
            if key == "embed_tokens.trellis":
                value = value[TOKENS]
                key += "[1:5]"
        hashes[key] = hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        return value

    emb = load("embed_tokens.trellis").view(-1, 97)
    signs = load("embed_tokens.signs").reshape(8, 256).repeat(len(TOKENS), 1)
    x = codec["dequant_rows"](emb, 6, table, signs=signs).view(-1, 2048)
    prefix = "layers.0.linear_attn."
    weights = {name: load(prefix+name) for name in ("conv1d.weight", "norm.weight", "dt_bias", "A_log")}
    for name in ("in_proj_qkv", "in_proj_z", "out_proj"):
        if load(prefix+name+".mul1").item() & 0xffffffff != 0x83dcd12d:
            raise ValueError("unexpected linear codebook")
        weights[name] = unpack(*(load(prefix+name+"."+part) for part in ("trellis", "suh", "svh")), table)
    for name in ("in_proj_a", "in_proj_b"):
        weights[name] = load(prefix+name+".weight").T
    def hc(site):
        path = f"layers.0.{site}_hyper_connection."
        return [load(path+name+".weight") for name in
                ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")]
    norm, *matrices = hc("attn")
    mlp_norm, *mlp_matrices = hc("mlp")
    predicted = {}
    report = {"program": program, "tokens": TOKENS, "torch": torch.__version__,
              "rows_sha256": digest(a.rows) if a.rows else None,
              "codec": digest(a.codec), "tensors": hashes, "arms": {}, "expert_reference": {}}
    exl = torch.frombuffer(bytearray((a.trace/"attn_out.f32").read_bytes()), dtype=torch.float32)
    eps = cfg["rms_norm_eps"]
    for arm in ("f32", "bf16"):
        root = a.trace/arm
        logits = (root/f"probe-logits-{arm}.bin").read_bytes()
        if len(logits) != len(TOKENS)*VOCAB*4 or hashlib.sha256(logits[-VOCAB*4:]).hexdigest() != ref["native"][arm]["sha256"]:
            raise ValueError("native logits changed")
        def read(name):
            raw = (root/f"probe-{name}-{arm}.bin").read_bytes()
            return torch.frombuffer(bytearray(raw), dtype=torch.float32)
        if not torch.equal(read("entry"), x[-1]):
            raise ValueError("embedding mismatch")
        def rounded(t):
            return t.bfloat16() if arm == "bf16" else t
        reads = [gate(row.repeat(4), norm, *map(rounded, matrices), eps) for row in x]
        mixed = torch.stack([mix for mix, _ in reads])
        ideal = recurrent(mixed, {k: rounded(v) for k,v in weights.items()}, eps)
        wide = x[-1].double() + reads[-1][1][:, None] * ideal
        predicted[arm] = gate(wide, mlp_norm, *map(rounded, mlp_matrices), eps)[0]
        actual = read("attn_out")
        report["arms"][arm] = {"mix": metrics(read("attn_mix"), mixed[-1]),
                               "output": metrics(actual, ideal), "native_vs_exl": metrics(actual, exl)}
        if arm == "f32":
            report["exl_vs_f32_reference"] = metrics(exl, ideal)
    check_experts(load, table, a.trace, report, predicted)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
