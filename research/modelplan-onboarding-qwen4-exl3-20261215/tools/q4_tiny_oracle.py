"""Independent Qwen4-MoE F32 oracle. Run in the fixture export directory."""
import copy
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

import torch
import torch.nn.functional as F
import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


NAMES = {
    "GdnQkv": "linear_attn.in_proj_qkv.weight",
    "GdnGate": "linear_attn.in_proj_z.weight",
    "GdnBeta": "linear_attn.in_proj_b.weight",
    "GdnAlpha": "linear_attn.in_proj_a.weight",
    "GdnA": "linear_attn.A_log",
    "GdnDtBias": "linear_attn.dt_bias",
    "GdnConv1d": "linear_attn.conv1d.weight",
    "GdnNorm": "linear_attn.norm.weight",
    "GdnOutput": "linear_attn.out_proj.weight",
    "MoeRouter": "mlp.gate.weight",
    "MoeExpertDownBank": "mlp.experts.down_proj",
    "SharedMlpGate": "mlp.shared_expert.gate_proj.weight",
    "SharedMlpUp": "mlp.shared_expert.up_proj.weight",
    "SharedMlpDown": "mlp.shared_expert.down_proj.weight",
    "SharedMlpInputGate": "mlp.shared_expert_gate.weight",
    "Query": "self_attn.q_proj.weight",
    "Key": "self_attn.k_proj.weight",
    "Value": "self_attn.v_proj.weight",
    "AttentionOutput": "self_attn.o_proj.weight",
    "QueryNorm": "self_attn.q_norm.weight",
    "KeyNorm": "self_attn.k_norm.weight",
}


def inputs():
    # The single key head in this fixture makes the HF value-head permutation identity.
    lines = Path("fixture.tsv").read_text().splitlines()
    ids = torch.tensor([json.loads(lines[0].split("\t")[1])])
    weights, glue, experts = {}, {}, {}
    for line in lines[1:]:
        name, shape, data = line.split("\t")
        x = torch.tensor(json.loads(data)).reshape(json.loads(shape))
        if name == "TokenEmbedding":
            key = "trunk.embed_tokens.weight"
        elif name.startswith("Family"):
            key = name.split('"')[3]
            if key.endswith(".ngram_embedding"):
                key += ".weight"
        elif name.startswith("Mtp"):
            glue[name.split("tensor: ")[1].split()[0]] = x
            continue
        else:
            i, field = re.fullmatch(r"Layer \{ index: (\d+), tensor: (\w+) \}", name).groups()
            prefix = f"trunk.layers.{i}." if i != "4" else "mtp.layers.0."
            if field in ("MoeExpertGateBank", "MoeExpertUpBank"):
                experts.setdefault(prefix, {})[field] = x
                continue
            key = prefix + NAMES[field]
            if field == "GdnA":
                x = (-x).log()
            if field == "SharedMlpInputGate":
                x = x.unsqueeze(0)
        if key.endswith("conv1d.weight"):
            x = x.unsqueeze(1)
        if key.endswith(("hc_norm.weight", ".q_norm.weight", ".k_norm.weight",
                         "_layernorm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight")):
            x = x - 1
        weights[key] = x
    for prefix, bank in experts.items():
        weights[prefix+"mlp.experts.gate_up_proj"] = torch.cat(
            [bank["MoeExpertGateBank"], bank["MoeExpertUpBank"]], dim=1)
    return ids, weights, glue


@torch.no_grad()
def run(repo):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    text = (repo/"crates/memra-gguf/src/model_packs/qwen4_moe/mod.rs").read_text()
    config = json.loads(text.split("fn tiny_plan()")[1].split('r#"')[1].split('"#')[0])
    cfg = hf.Qwen4MoeTextConfig(**config["text_config"])
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    assert cfg.linear_num_key_heads == 1 and cfg.num_hidden_layers == 4
    ids, weights, glue = inputs()
    model = hf.Qwen4MoeTextModel(cfg).float().eval()
    # The synthetic table carries its own exact integer buffers and three pad rows.
    table = weights["trunk.layers.1.ple.ple_embedding.ngram_embedding.weight"]
    model.layers[1].ple.ple_embedding.ngram_embedding = torch.nn.Embedding(*table.shape)
    draft = copy.deepcopy(cfg)
    draft.num_hidden_layers, draft.layer_types, draft.ple_layer_ids = 1, ["indexed_attention"], []
    layer = hf.Qwen4MoeTextDecoderLayer(draft, 0).float().eval()
    mixer = hf.Qwen4MoeTextGatedResidual(draft, use_combine=False).float().eval()
    for prefix, module in [("trunk.", model), ("mtp.layers.0.", layer), ("mtp.hyper_connection_mixer.", mixer)]:
        module.load_state_dict({k[len(prefix):]: weights.pop(k) for k in list(weights) if k.startswith(prefix)}, strict=True)
    assert not weights
    out = {}
    masks = []
    model.layers[-1].register_forward_pre_hook(
        lambda module, args, kwargs: masks.append(kwargs["attention_mask"]), with_kwargs=True)
    for i, block in enumerate(model.layers):
        block.register_forward_hook(lambda m, args, y, i=i: out.update({f"layer{i}": y.clone()}))
    # The generic tiny fixture uses the embedding as the output projection.
    head = model.embed_tokens.weight
    out["main"] = F.linear(model(input_ids=ids, use_cache=False).last_hidden_state, head)
    # Transformers has no MTP wrapper. Apply the two shared per-stream projections
    # as in research/qwen4exp-bringup-20260829/tinyparity/dump-hf-goldens.py.
    def project(x, name):
        w = glue[name+"Norm"]
        normed = F.rms_norm(x, w.shape, w, cfg.rms_norm_eps)
        return F.linear(normed.unflatten(-1, (-1, cfg.hidden_size)), glue[name+"Projection"])
    x = (project(model.embed_tokens(ids), "Embedding") + project(out["layer3"], "Hidden")).flatten(-2)
    n = ids.size(1)
    # 5.27 uses a compression mask as input, then builds the causal mask internally.
    mask, = masks
    out["hidden"] = layer(x, position_embeddings=model.rotary_emb(x, torch.arange(n)[None]), attention_mask=mask)
    out["mtp:0"] = F.linear(mixer(out["hidden"]), head)
    return out


if __name__ == "__main__":
    print("torch", torch.__version__, "transformers", transformers.__version__)
    for p in (Path(hf.__file__), Path("fixture.tsv")):
        print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
    outputs = run(Path(sys.argv[1]))
    reference = {k: torch.tensor(json.loads(v)) for k,v in
                 (line.split("\t") for line in Path("reference.tsv").read_text().splitlines())}
    assert outputs.keys() == reference.keys()
    for name, t in outputs.items():
        other = reference[name].view_as(t)
        print(name, tuple(t.shape), "max_abs", float((t-other).abs().max()),
              "argmax", t.argmax(-1).tolist(), other.argmax(-1).tolist())
        torch.testing.assert_close(t, other, rtol=1e-5, atol=1e-5)
        if name in ("main", "mtp:0"):
            assert torch.equal(t.argmax(-1), other.argmax(-1))
    with Path("hf-oracle.tsv").open("x") as f:
        print("stream\tposition\ttoken\tlogit_f32_bits", file=f)
        for name in ("main", "mtp:0"):
            for pos, row in enumerate(outputs[name][0]):
                for token, value in enumerate(row.tolist()):
                    print(name, pos, token, struct.pack(">f", value).hex(), sep="\t", file=f)
