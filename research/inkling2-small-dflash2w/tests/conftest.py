import json
import os
import sys

import pytest
import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import write_shard  # noqa: E402

TINY = dict(target_hidden=64, vocab_size=1000, draft_vocab=256, hidden=64, layers=2, intermediate=128, heads=4,
            kv_heads=2, head_dim=16, sliding_window=40, block_size=8, mask_token_id=999, base_rank=32,
            conv_group=16, refine_rank=16, refine_heads=2, refine_head_dim=16, refine_passes=2,
            selector_top_k=4, selector_rank=16)
LIVE = 300   # tokens of the synthetic language; labels live in [0, LIVE)


def tap_table(n_taps=4):
    return torch.randn(TINY["vocab_size"], n_taps, TINY["target_hidden"], generator=torch.Generator().manual_seed(0))


def make_data(d, shards=2, n=700, fp8=True, soft=True, seed=0, n_taps=4, tap_layers=None):
    """Synthetic greedy chains: next = (id + 1) % LIVE; data follows the chain 90% of the time."""
    os.makedirs(d, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    R = tap_table(n_taps)
    for s in range(shards):
        ids, doc, d_id = [], [], 0
        while len(ids) < n:
            L = int(torch.randint(12, 160, (1,), generator=g))
            t = int(torch.randint(0, LIVE, (1,), generator=g))
            for _ in range(L):
                ids.append(t)
                doc.append(d_id)
                nxt = (t + 1) % LIVE
                t = nxt if torch.rand(1, generator=g).item() < 0.9 else int(torch.randint(0, 400, (1,), generator=g))
            d_id += 1
        ids, doc = torch.tensor(ids[:n]), torch.tensor(doc[:n])
        nxt = (ids + 1) % LIVE
        taps = R[ids] + 0.01 * torch.randn(n, n_taps, TINY["target_hidden"], generator=g)
        ti = tp = None
        if soft:
            ti = torch.stack([nxt] + [torch.randint(0, 1000, (n,), generator=g) for _ in range(7)], 1)
            tp = torch.tensor([0.7, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01]).expand(n, 8)
        write_shard(os.path.join(d, f"shard_{s:03d}.safetensors"), taps, ids, nxt, doc, ti, tp, fp8=fp8,
                    tap_layers=tap_layers)
    return d


def make_target(d):
    """Fake target checkpoint: sharded safetensors + index, with a decoy MTP embedding."""
    os.makedirs(d, exist_ok=True)
    g = torch.Generator().manual_seed(1)
    V, H = TINY["vocab_size"], TINY["target_hidden"]
    emb = torch.randn(V, H, generator=g).bfloat16()
    head = (torch.randn(V, 16, generator=g) @ torch.randn(16, H, generator=g) + 0.1 * torch.randn(V, H, generator=g)).bfloat16()
    save_file({"model.llm.embed_tokens.weight": emb, "model.mtp.0.embed_tokens.weight": torch.zeros(V, H).bfloat16()},
              os.path.join(d, "model-00001-of-00002.safetensors"))
    save_file({"model.llm.lm_head.weight": head}, os.path.join(d, "model-00002-of-00002.safetensors"))
    wm = {"model.llm.embed_tokens.weight": "model-00001-of-00002.safetensors",
          "model.mtp.0.embed_tokens.weight": "model-00001-of-00002.safetensors",
          "model.llm.lm_head.weight": "model-00002-of-00002.safetensors"}
    json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    return d, emb, head


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    tgt, emb, head = make_target(str(root / "target"))
    return {"root": root, "target": tgt, "emb": emb, "head": head,
            "data": make_data(str(root / "data"), fp8=True, soft=True, seed=0),
            "data_bf16": make_data(str(root / "data_bf16"), shards=1, fp8=False, soft=False, seed=1),
            "eval": make_data(str(root / "eval"), shards=1, fp8=True, soft=False, seed=2)}
