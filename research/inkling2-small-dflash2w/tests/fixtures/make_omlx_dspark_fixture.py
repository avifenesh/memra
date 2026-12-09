"""Parity fixture: run the real oMLX Inkling-2 DSpark (omlx/patches/inkling2/dspark.py, driven through
omlx/speculative/dflash/drafter.py DFlashDrafter._draft_batched) on a tiny random config, MLX on CPU, fp32.

Run with an oMLX checkout's venv (needs mlx + mlx_vlm + omlx), from that checkout:
  cd /Users/avifenesh/opt/up-0848207b && .venv/bin/python \
      <pkg>/tests/fixtures/make_omlx_dspark_fixture.py <pkg>/tests/fixtures

Writes tiny_mtp.safetensors (mtp.safetensors naming), tiny_target.safetensors (embed, embed_norm, unembed)
and omlx_dspark_cases.safetensors (contexts, anchors, oMLX proposals and per-step logits) + config JSON in the
metadata. tests/test_dspark.py replays them through dspark.DSpark.

Two storage-precision steps of oMLX's bind() are undone so the fixture checks the math at fp32: bind() casts the
softmax(fuse_weight) mixtures to bf16 and stores the folded unembed @ hidden_out in bf16. Both are recomputed in fp32
after bind (same formula).
"""
import json
import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

mx.set_default_device(mx.cpu)

from omlx.patches.inkling2 import dspark as ink  # noqa: E402
from omlx.speculative.dflash import drafter as dd  # noqa: E402

OUT = sys.argv[1]
CFG = dict(hidden_size=32, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
           intermediate_size=48, rms_norm_eps=1e-6, rope_theta=10000.0, local_layer_ids=[0, 2], sliding_window=6,
           block_size=4, markov_rank=8, target_layer_ids=[1, 2, 3, 5, 6], vocab_size=64, unpadded_vocab_size=60,
           final_logit_softcapping=30.0)
CASES = [(1, 7), (3, 11), (5, 2), (8, 40)]       # (context rows, anchor id); window 6 -> 5 ring slots

mx.random.seed(0)
cfg = ink.Inkling2DSparkConfig(**CFG)
model = ink.Inkling2DSparkModel(cfg)
params = {}
for k, v in nn.utils.tree_flatten(model.parameters()):
    if k.endswith("norm.weight") or k.endswith("_norm.weight") or k.endswith("layernorm.weight"):
        params[k] = 1.0 + 0.1 * mx.random.normal(v.shape)
    elif k == "fuse_weight":
        params[k] = mx.random.normal(v.shape)
    elif k == "mask_embed":
        params[k] = mx.random.normal(v.shape)
    else:
        params[k] = mx.random.normal(v.shape) * 0.2
model.load_weights(list(params.items()), strict=True)
mx.eval(model.parameters())
H, V = CFG["hidden_size"], CFG["vocab_size"]
embed = nn.Embedding(V, H)
embed_norm = nn.RMSNorm(H, eps=CFG["rms_norm_eps"])
embed_norm.weight = 1.0 + 0.1 * mx.random.normal((H,))
lm_head = nn.Linear(H, V, bias=False)
mx.eval(embed.parameters(), embed_norm.parameters(), lm_head.parameters())
target = SimpleNamespace(model=SimpleNamespace(embed=embed, embed_norm=embed_norm), lm_head=lm_head)
model.bind(target)
# undo bf16 storage of the mixtures and the fold (see docstring)
alpha = mx.softmax(model.fuse_weight.astype(mx.float32), axis=-1)
for i, layer in enumerate(model.layers):
    layer.self_attn._alpha = alpha[i]
model.markov_head._alpha = alpha[-1]
mh = model.markov_head
mh._fold_weight = lm_head.weight @ mh.hidden_out.weight
mh._fold_bias = lm_head.weight @ mh.hidden_out.bias
model.context_dtype = mx.float32

record = []
orig = ink.Inkling2MarkovHead.apply_step_logits


def recording(self, base_logits, prev_tokens):
    out = orig(self, base_logits, prev_tokens)
    record.append(np.array(out))
    return out


ink.Inkling2MarkovHead.apply_step_logits = recording

tensors = {}
T = len(CFG["target_layer_ids"])
for ci, (n, anchor) in enumerate(CASES):
    drafter = dd.DFlashDrafter(model, block_size=cfg.block_size, source_path="tiny", adaptive=False,
                               mask_embedding=model.mask_embed)
    drafter.context_copy = False
    mx.random.seed(100 + ci)
    context = mx.random.normal((1, n, T * H))
    record.clear()
    props = drafter._draft_batched([(SimpleNamespace(uid=0), drafter._row(0), context, mx.array([anchor]), None)])
    toks = props[0][0]
    toks = mx.concatenate(toks) if isinstance(toks, list) else toks.reshape(-1)
    tensors[f"case{ci}.context"] = np.array(context[0])
    tensors[f"case{ci}.anchor"] = np.array([anchor], dtype=np.int64)
    tensors[f"case{ci}.tokens"] = np.array(toks).astype(np.int64).reshape(-1)
    tensors[f"case{ci}.step_logits"] = np.concatenate(record, 0).astype(np.float32)

from safetensors.numpy import save_file  # noqa: E402

os.makedirs(OUT, exist_ok=True)
save_file({k: np.array(v, dtype=np.float32) for k, v in params.items()}, os.path.join(OUT, "tiny_mtp.safetensors"))
save_file({"model.llm.embed.weight": np.array(embed.weight, dtype=np.float32),
           "model.llm.embed_norm.weight": np.array(embed_norm.weight, dtype=np.float32),
           "model.llm.unembed.weight": np.array(lm_head.weight, dtype=np.float32)},
          os.path.join(OUT, "tiny_target.safetensors"))
save_file(tensors, os.path.join(OUT, "omlx_dspark_cases.safetensors"),
          metadata={"config": json.dumps(CFG), "cases": json.dumps(CASES), "producer": "make_omlx_dspark_fixture.py"})
print("wrote", len(tensors), "case tensors;", {k: v.tolist() for k, v in tensors.items() if k.endswith("tokens")})
