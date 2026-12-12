#!/usr/bin/env python3
"""Goldens for the qwen4_moe parity gates, on the RTX 5090 Laptop host (CPU, 60 GB RAM).

The reference is transformers 5.27.0 Qwen4MoeForConditionalGeneration run on the SAME weights
the engine loads (Avifenesh/Qwen4-35B-A3B-NVFP4), so quantization error stays out of the parity
comparison. Two modules are replaced before the model is built, because a BF16 materialization
(60 GB of experts + a 41 GB n-gram table) does not fit this host:

  * Qwen4MoeTextExperts -> NVFP4 experts: per routed expert, w = e2m1(code) * e4m3(block scale)
    * weight_scale_2 in f32 (memra's host decoder chain, dsv4::dequant_nvfp4_expert), cast to
    BF16, then HF's own loop (gate/up linear, act, down, routing weight, index_add).
  * the n-gram nn.Embedding -> FP8 gather: row = e4m3(byte) * weight_scale in f32, cast to BF16.

Everything else loads from the checkpoint as BF16 into an otherwise stock model; any parameter
left uninitialized aborts. mtp.* is not loaded (Qwen4MoePreTrainedModel ignores it too).

Outputs under <outdir> (formats of research/qwen4exp-bringup-20260829/make-goldens.py):
  greedy-goldens.json  {prompt: [64 greedy token ids]}
  hidden-goldens.pt    layer{i} wide-stream outputs, exit_mixer, logits, input_ids
  meta.json            versions, prompts, tokenizer dir, timings

Usage: make-goldens-nvfp4.py <model_dir> <outdir> [--threads N] [--new-tokens N]
"""
import argparse, json, os, sys, time, glob

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("outdir")
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--new-tokens", type=int, default=64)
ap.add_argument("--skip-greedy", action="store_true")
ap.add_argument("--long-ids", help="space/comma separated token ids file: long-context mode")
ap.add_argument("--long-n", type=int, default=2048)
ap.add_argument("--tail", type=int, default=64, help="long mode: rows kept per record")
ap.add_argument("--long-new", type=int, default=32, help="long mode: greedy continuation tokens")
args = ap.parse_args()

import torch
from torch import nn
import transformers
from safetensors import safe_open

torch.set_num_threads(args.threads)
torch.set_grad_enabled(False)
os.makedirs(args.outdir, exist_ok=True)
t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

import transformers.models.qwen4_moe.modeling_qwen4_moe as M  # generated file: its own class copies
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)

def e4m3_f32(u8):
    return u8.view(torch.float8_e4m3fn).to(torch.float32)

def dequant_nvfp4(codes, scales, scale_2):
    """codes u8 [out, in/2] (low nibble = even column), scales u8 e4m3 [out, in/16]."""
    lo = (codes & 0x0F).long()
    hi = (codes >> 4).long()
    q = torch.stack([E2M1[lo], E2M1[hi]], dim=-1).reshape(codes.shape[0], codes.shape[1] * 2)
    s = e4m3_f32(scales).repeat_interleave(16, dim=1)
    return ((q * s) * scale_2).to(torch.bfloat16)

class Nvfp4Experts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = M.ACT2FN[config.hidden_act]
        self.packed = {}  # proj -> (codes[E], scales[E], scale_2[E])

    def weight(self, proj, e):
        codes, scales, s2 = self.packed[proj]
        return dequant_nvfp4(codes[e], scales[e], float(s2[e]))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up = torch.cat([self.weight("gate_proj", expert_idx), self.weight("up_proj", expert_idx)], dim=0)
            gate, up = nn.functional.linear(current_state, gate_up).chunk(2, dim=-1)
            current = self.act_fn(gate) * up
            current = nn.functional.linear(current, self.weight("down_proj", expert_idx))
            current = current * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
        return final_hidden_states

class Fp8Rows(nn.Module):
    """Stand-in for the n-gram nn.Embedding: bf16(e4m3(row) * scale)."""
    def __init__(self, rows, dim):
        super().__init__()
        self.rows, self.dim = rows, dim
        self.table = None
        self.scale = None
        self.register_buffer("weight", torch.empty(0), persistent=False)  # a real device for HF's placement probe
    def forward(self, ids):
        flat = ids.reshape(-1)
        out = (e4m3_f32(self.table[flat]) * self.scale).to(torch.bfloat16)
        return out.reshape(*ids.shape, self.dim)

M.Qwen4MoeTextExperts = Nvfp4Experts
_orig_ng_init = M.Qwen4MoeTextNGramEmbedding.__init__
def _ng_init(self, config, embedding_dim, layer_idx, ple_layer_index=0):
    with torch.device("meta"):
        _orig_ng_init(self, config, embedding_dim, layer_idx, ple_layer_index)
    emb = self.ngram_embedding
    self.ngram_embedding = Fp8Rows(emb.num_embeddings, emb.embedding_dim)
    for name, buf in list(self._buffers.items()):  # persistent buffers: filled from the checkpoint
        self._buffers[name] = torch.empty(buf.shape, dtype=buf.dtype)
M.Qwen4MoeTextNGramEmbedding.__init__ = _ng_init
# HF's random init must skip the two stand-ins (their weights come from the checkpoint).
_orig_init_weights = M.Qwen4MoePreTrainedModel._init_weights
def _init_weights(self, module):
    if isinstance(module, (Nvfp4Experts, Fp8Rows)):
        return
    return _orig_init_weights(self, module)
M.Qwen4MoePreTrainedModel._init_weights = _init_weights

cfg = AutoConfig.from_pretrained(args.model_dir)
if hasattr(cfg, "quantization_config"):
    delattr(cfg, "quantization_config")
log(f"transformers {transformers.__version__} torch {torch.__version__}; building model shell")
model = Qwen4MoeForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16)
model.eval()
_rss_gb = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
log(f"shell built, rss {_rss_gb:.1f} GiB")
if _rss_gb > 16:
    sys.exit("shell is larger than the dense weights: a class patch did not take")

params = dict(model.named_parameters())
buffers = dict(model.named_buffers())
assigned = set()

def set_tensor(name, t):
    mod_name, _, leaf = name.rpartition(".")
    mod = model.get_submodule(mod_name)
    if leaf in mod._parameters:
        cur = mod._parameters[leaf]
        if tuple(cur.shape) != tuple(t.shape):
            sys.exit(f"shape mismatch {name}: model {tuple(cur.shape)} ckpt {tuple(t.shape)}")
        mod._parameters[leaf] = nn.Parameter(t.to(cur.dtype), requires_grad=False)
    elif leaf in mod._buffers:
        cur = mod._buffers[leaf]
        if tuple(cur.shape) != tuple(t.shape):
            sys.exit(f"shape mismatch {name}: model {tuple(cur.shape)} ckpt {tuple(t.shape)}")
        mod._buffers[leaf] = t.to(cur.dtype) if cur.dtype.is_floating_point else t
    else:
        sys.exit(f"no parameter or buffer {name}")
    assigned.add(name)

files = sorted(glob.glob(os.path.join(args.model_dir, "model-*.safetensors")))
experts = {}   # (layer, proj) -> {e: (codes, scales, s2)}
shards = {}    # layer -> {i: tensor}
ng_scale = {}
skipped = 0
for f in files:
    with safe_open(f, framework="pt") as sf:
        for key in sf.keys():
            if key.startswith("mtp."):
                skipped += 1
                continue
            if ".mlp.experts." in key:
                rest = key.split(".mlp.experts.")[1]
                e, proj, kind = rest.split(".", 2)
                layer = int(key.split(".layers.")[1].split(".")[0])
                slot = experts.setdefault((layer, proj), {}).setdefault(int(e), {})
                slot[kind] = sf.get_tensor(key)
                continue
            if ".ngram_embedding.shard_" in key:
                layer = int(key.split(".layers.")[1].split(".")[0])
                idx = int(key.split(".shard_")[1].split(".")[0])
                shards.setdefault(layer, {})[idx] = sf.get_tensor(key)
                continue
            if key.endswith(".ngram_embedding.weight_scale"):
                layer = int(key.split(".layers.")[1].split(".")[0])
                ng_scale[layer] = float(sf.get_tensor(key).float().item())
                continue
            set_tensor(key, sf.get_tensor(key))
    log(f"read {os.path.basename(f)}")

for (layer, proj), per in experts.items():
    mod = model.get_submodule(f"model.language_model.layers.{layer}.mlp.experts")
    n = len(per)
    codes = torch.stack([per[e]["weight"] for e in range(n)])
    scales = torch.stack([per[e]["weight_scale"].view(torch.uint8) for e in range(n)])
    s2 = torch.stack([per[e]["weight_scale_2"].float().reshape(()) for e in range(n)])
    mod.packed[proj] = (codes, scales, s2)
for layer, parts in shards.items():
    mod = model.get_submodule(f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding")
    table = torch.cat([parts[i] for i in range(len(parts))]).view(torch.uint8)
    if tuple(table.shape) != (mod.rows, mod.dim):
        sys.exit(f"ngram table shape {tuple(table.shape)} != model ({mod.rows}, {mod.dim})")
    mod.table = table
    mod.scale = ng_scale[layer]
log(f"experts {len(experts)} (layer,proj) banks, ngram tables {sorted(shards)}, mtp tensors skipped {skipped}")

missing = [n for n in list(params) if n not in assigned]
missing_buf = [n for n, b in model.named_buffers()
               if n not in assigned and b.is_meta]
if missing or missing_buf:
    sys.exit(f"uninitialized: params {missing[:10]} ({len(missing)}), meta buffers {missing_buf[:10]}")
log("all parameters bound")

if args.long_ids:
    # Long-context golden (t >= 64 exercises pfgemm; t > 2048/4 blocks exercises the QSA indexer):
    # the first --long-n ids of a real-text file, records cut to the last --tail rows, and the
    # gate-input files written directly (manifest.tsv, *.bin, input-ids.txt, prompts.tsv).
    import re
    raw = open(args.long_ids).read()
    ids_all = [int(x) for x in re.split(r"[\s,]+", raw.strip()) if x]
    ids = torch.tensor([ids_all[:args.long_n]])
    K = args.tail
    caps = {}
    lm = model.model.language_model
    hooks = [layer.register_forward_hook(
        lambda mod, a, o, i=i: caps.__setitem__(f"layer{i}", (o[0] if isinstance(o, tuple) else o)[:, -K:].detach().float().cpu()))
        for i, layer in enumerate(lm.layers)]
    hooks.append(lm.hyper_connection_mixer.register_forward_hook(
        lambda mod, a, o: caps.__setitem__("exit_mixer", (o[0] if isinstance(o, tuple) else o)[:, -K:].detach().float().cpu())))
    out = model(ids, logits_to_keep=K)
    for h in hooks:
        h.remove()
    caps["logits"] = out.logits[:, -K:].detach().float().cpu()
    log(f"long forward T={ids.shape[1]} tail={K}; last-row argmax {caps['logits'][0, -1].argmax().item()}")
    rows = []
    for name, t in sorted(caps.items()):
        t = t.squeeze(0).contiguous()
        fn = f"{name}.bin"
        t.numpy().astype("<f4").tofile(os.path.join(args.outdir, fn))
        rows.append(f"{name}\t{t.shape[0]}\t{t.shape[1]}\t{fn}")
    open(os.path.join(args.outdir, "manifest.tsv"), "w").write("\n".join(rows) + "\n")
    open(os.path.join(args.outdir, "input-ids.txt"), "w").write(" ".join(map(str, ids[0].tolist())))
    seq = model.generate(ids, max_new_tokens=args.long_new, do_sample=False, pad_token_id=248044)
    cont = seq[0, ids.shape[1]:].tolist()
    open(os.path.join(args.outdir, "prompts.tsv"), "w").write(
        f"0\t{','.join(map(str, ids[0].tolist()))}\t{','.join(map(str, cont))}\n")
    json.dump({"transformers": transformers.__version__, "torch": torch.__version__, "long_n": args.long_n,
               "tail": K, "long_new": args.long_new, "ids_file": args.long_ids,
               "seconds": round(time.time() - t0, 1)},
              open(os.path.join(args.outdir, "meta.json"), "w"), indent=1)
    log(f"long greedy {args.long_new}: {cont}")
    log("done")
    sys.exit(0)

tok = AutoTokenizer.from_pretrained(os.path.join(args.model_dir, "tokenizer-compat"))
PROMPTS = [
    "Write a Python function to merge two sorted linked lists.",
    "The capital of Australia is",
    "def fib(n):\n    ",
    "Translate to French: the weather is nice today.",
]

probe = "The quick brown fox jumps over the lazy dog."
ids = tok(probe, return_tensors="pt").input_ids
captures = {}
lm = model.model.language_model
hooks = [layer.register_forward_hook(
    lambda mod, a, o, i=i: captures.__setitem__(f"layer{i}", (o[0] if isinstance(o, tuple) else o).detach().float().cpu()))
    for i, layer in enumerate(lm.layers)]
hooks.append(lm.hyper_connection_mixer.register_forward_hook(
    lambda mod, a, o: captures.__setitem__("exit_mixer", (o[0] if isinstance(o, tuple) else o).detach().float().cpu())))
logits = model(ids).logits.detach().float().cpu()
for h in hooks:
    h.remove()
captures["logits"] = logits
captures["input_ids"] = ids
torch.save(captures, os.path.join(args.outdir, "hidden-goldens.pt"))
log(f"hidden goldens: probe T={ids.shape[1]} argmax {logits[0].argmax(-1).tolist()}")

greedy = {}
if not args.skip_greedy:
    for p in PROMPTS:
        pids = tok(p, return_tensors="pt").input_ids
        seq = model.generate(pids, max_new_tokens=args.new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        greedy[p] = seq[0, pids.shape[1]:].tolist()
        log(f"greedy {p[:40]!r}: {tok.decode(greedy[p])[:80]!r}")
    json.dump(greedy, open(os.path.join(args.outdir, "greedy-goldens.json"), "w"), indent=1)

json.dump({"transformers": transformers.__version__, "torch": torch.__version__,
           "model_dir": args.model_dir, "tokenizer": "tokenizer-compat", "threads": args.threads,
           "probe": probe, "prompts": PROMPTS, "new_tokens": args.new_tokens,
           "seconds": round(time.time() - t0, 1)},
          open(os.path.join(args.outdir, "meta.json"), "w"), indent=1)
log("done")
