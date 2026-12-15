"""Check both layer-zero residual reads using independent CPU reductions."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import torch
from safetensors import safe_open

from ada_checkpoint import TOKENS, VOCAB, digest


def metrics(x, y):
    if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("invalid comparison rows")
    error = (x.double() - y.double()).abs()
    return {"max_abs": error.max().item(), "mean_abs": error.mean().item(),
            "mismatches": int((x.float().view(torch.int32) != y.float().view(torch.int32)).sum())}


def gate(x, norm, down, up, inject, eps):
    x = x.double().view(4, 2048)
    normed = x * torch.rsqrt(x.square().mean(1, keepdim=True) + eps) * (1 + norm.double().view_as(x))
    flat = normed.flatten()
    low = torch.nn.functional.silu((down.double() @ flat) / 4)
    mix = (torch.sigmoid(up.double() @ low).view_as(x) * normed).mean(0)
    return mix, 2 * torch.sigmoid((inject.double() @ flat) / 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "codec", "trace", "reference"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    cfg = json.loads((a.model/"config.json").read_text())["text_config"]
    ref = json.loads((a.reference/"comparison.json").read_text())
    program = json.loads((a.trace/"program.json").read_text())
    if (ref["tokens"] != TOKENS or (a.trace/"input-ids.txt").read_text().split() != list(map(str, TOKENS))
            or ref["manifest"] != digest(a.model/"MANIFEST.sha256") or ref["manifest"] != program["manifest"]
            or ref["oracle"] != digest(a.trace/"logits.f32") or program["oracle"] != ref["oracle"]
            or (cfg["hc_count"], cfg["hidden_size"], cfg["hc_lowrank"]) != (4, 2048, 256)):
        raise ValueError("unexpected checkpoint or trace")
    if digest(a.codec) != "61b006490d62da3aacc7e49463479bf64458e1996b58bff83feacc3018bcdf9d":
        raise ValueError("expected the pinned ExLlamaV3 codec")
    codec = runpy.run_path(str(a.codec))
    files = json.loads((a.model/"model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}

    def tensor(key):
        key = "model.language_model." + key
        with safe_open(a.model/files[key], framework="pt", device="cpu") as f:
            value = f.get_tensor(key)
        if key.endswith("trellis"):
            value = value[TOKENS[-1]]
        tensors[key] = hashlib.sha256(value.numpy().tobytes()).hexdigest()
        return value

    embedding = codec["dequant_rows"](tensor("embed_tokens.trellis").reshape(8, 97), 6,
                                      codec["mul1_codebook"]("cpu"), signs=tensor("embed_tokens.signs")).flatten()
    report = {"program": program, "tensors": tensors, "torch": torch.__version__, "arms": {}}
    for arm in ("exl", "f32", "bf16"):
        def read(name):
            path = a.trace/f"{name}.f32" if arm == "exl" else a.trace/arm/f"probe-{name}-{arm}.bin"
            return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32)

        if arm != "exl":
            raw = (a.trace/arm/f"probe-logits-{arm}.bin").read_bytes()
            if (len(raw) != len(TOKENS)*VOCAB*4 or
                    hashlib.sha256(raw[-VOCAB*4:]).hexdigest() != ref["native"][arm]["sha256"]):
                raise ValueError("native logits changed")
        entry = read("entry")
        result = {"entry": metrics(entry, embedding)}
        for site, x in [("attn", entry.repeat(4)), ("mlp", read("attn_wide"))]:
            prefix = f"layers.0.{site}_hyper_connection."
            norm = tensor(prefix + "hc_norm.weight")
            matrices = [tensor(prefix + k + ".weight") for k in
                        ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")]
            if arm == "bf16":
                matrices = [m.bfloat16() for m in matrices]
            mix, post = gate(x, norm, *matrices, cfg["rms_norm_eps"])
            actual = read(site+"_mix")
            result[site] = {"vs_double": metrics(actual, mix),
                            "vs_half": metrics(actual, mix.half().float())}
            if site == "attn":
                predicted = x.view(4, 2048).double() + post[:, None] * read("attn_out").double()
                result["attn_write"] = metrics(read("attn_wide"), predicted.flatten())
        report["arms"][arm] = result
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
