"""Load single tensors (embedding, lm_head) from a target checkpoint by name pattern.

Accepts a directory with model.safetensors.index.json, the index file itself, or a
single .safetensors file. Only the shard holding the requested tensor is opened
(memory-mapped) and only that tensor is read.
"""
from __future__ import annotations

import json
import os
import re

import torch
from safetensors import safe_open

PATTERNS = {
    "embed": [r"embed_tokens\.weight$", r"(^|\.)wte\.weight$", r"tok_embeddings\.weight$", r"word_embeddings\.weight$",
              r"(^|\.)embed\.weight$"],                                  # Inkling: model.llm.embed.weight
    "lm_head": [r"(^|\.)lm_head\.weight$", r"(^|\.)output\.weight$", r"embed_out\.weight$",
                r"(^|\.)unembed\.weight$"],                              # Inkling: model.llm.unembed.weight (untied)
    "embed_norm": [r"(^|\.)embed_norm\.weight$"],                        # Inkling: RMSNorm applied to token embeddings
}
# names containing these belong to auxiliary heads / other modalities, not the text trunk
EXCLUDE = re.compile(r"(mtp|draft|nextn|vision|visual|audio|encoder|speech|image)", re.I)


def weight_map(path):
    """Return {tensor_name: shard_file_path}."""
    if os.path.isdir(path):
        idx = os.path.join(path, "model.safetensors.index.json")
        if not os.path.exists(idx):
            files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
            out = {}
            for f in files:
                with safe_open(os.path.join(path, f), "pt") as h:
                    out.update({k: os.path.join(path, f) for k in h.keys()})
            return out
        path = idx
    if path.endswith(".json"):
        with open(path) as f:
            wm = json.load(f)["weight_map"]
        base = os.path.dirname(path)
        return {k: os.path.join(base, v) for k, v in wm.items()}
    with safe_open(path, "pt") as h:
        return {k: path for k in h.keys()}


def find_tensor(path, kind, name=None):
    wm = weight_map(path)
    if name is not None:
        if name not in wm:
            raise KeyError(f"{name} not in checkpoint")
        return name, wm[name]
    for pat in PATTERNS[kind]:
        hits = [k for k in wm if re.search(pat, k)]
        main = [k for k in hits if not EXCLUDE.search(k)] or hits
        if main:
            main.sort(key=len)
            if len(main) > 1 and len(main[0]) == len(main[1]):
                raise ValueError(f"ambiguous {kind} tensors {main}; pass the name explicitly")
            return main[0], wm[main[0]]
    raise KeyError(f"no {kind} tensor matching {PATTERNS[kind]}")


def load_target_tensor(path, kind, name=None, dtype=None, device="cpu", expect_shape=None):
    name, file = find_tensor(path, kind, name)
    with safe_open(file, "pt", device="cpu") as h:
        t = h.get_tensor(name)
    if expect_shape is not None and tuple(t.shape) != tuple(expect_shape):
        raise ValueError(f"{name} has shape {tuple(t.shape)}, expected {tuple(expect_shape)}")
    if dtype is not None:
        t = t.to(dtype)
    return t.to(device), name
