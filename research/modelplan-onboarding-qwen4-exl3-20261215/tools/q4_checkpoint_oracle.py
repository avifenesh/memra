#!/usr/bin/env python3
"""Transformers F32 oracle for memra model verify checkpoint on a 121 GiB host.

Same model, revision and tokens as the CLI's capture-hf-oracle.py, with one storage change.
An all-F32 load needs about 140 GB, so weights are stored BF16 (the checkpoint dtype) and
computed in F32: each decoder layer's parameters are upcast to F32 just before the layer runs
and restored to BF16 after it; the PLE n-gram table stays BF16 and only its gathered rows are
upcast. BF16 -> F32 -> BF16 is exact, so every value the forward reads equals the all-F32
load. Embeddings, the head, norms and buffers outside the decoder layers are F32 throughout.
The forward runs on CPU.
"""
import argparse, gc, json, struct, sys, time
import torch
import torch.nn.functional as F
import transformers
import transformers.utils.import_utils as _iu
from transformers import AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
p.add_argument("--threads", type=int, default=16)
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--receipt", required=True)
p.add_argument("--tokens", default="1,2,3,4")
a = p.parse_args()
if a.device == "cuda":
    # Same PyTorch reference paths as the CPU run: no Triton GDN / conv kernels, no TF32.
    for _name in ("is_flash_linear_attention_available", "is_causal_conv1d_available"):
        if hasattr(_iu, _name):
            setattr(_iu, _name, lambda *args, **kwargs: False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
tokens = [int(t) for t in a.tokens.split(",")]
t0 = time.time()
torch.set_num_threads(a.threads)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=False,
                                             device_map=("cuda" if a.device == "cuda" else None))
model.eval()
load_s = time.time() - t0

class Bf16TableUpcast(torch.nn.Module):
    def __init__(self, table):
        super().__init__()
        self.weight = table.weight  # BF16 storage, not copied
        self.padding_idx = table.padding_idx
    def forward(self, ids):
        return F.embedding(ids, self.weight, self.padding_idx).float()

tables = 0
for name, module in list(model.named_modules()):
    for child_name, child in list(module.named_children()):
        if child_name == "ngram_embedding" and isinstance(child, torch.nn.Embedding):
            setattr(module, child_name, Bf16TableUpcast(child)); tables += 1
table_params = {id(m.weight) for m in model.modules() if isinstance(m, Bf16TableUpcast)}
candidates = [(name, module) for name, module in model.named_modules()
              if name.split(".")[-1] == "layers" and isinstance(module, torch.nn.ModuleList)
              and len(module) == 40 and "visual" not in name and not name.startswith("mtp")]
assert len(candidates) == 1, f"expected one 40-layer text stack, found {[n for n, _ in candidates]}"
layers_name, layers = candidates[0]
print("text decoder layers:", layers_name, flush=True)
layer_params = {id(p) for layer in layers for p in layer.parameters()}
converted = 0
with torch.no_grad():
    # Everything outside the decoder layers (embeddings, head, exit mixer, vision) -> F32 now.
    for module in model.modules():
        for pname, param in list(module.named_parameters(recurse=False)):
            if id(param) in table_params or id(param) in layer_params or param.dtype == torch.float32:
                continue
            if param.is_floating_point():
                param.data = param.data.float(); converted += 1
        for bname, buf in list(module.named_buffers(recurse=False)):
            if buf.is_floating_point() and buf.dtype != torch.float32:
                setattr(module, bname, buf.float()); converted += 1
gc.collect()
def _params(layer):
    return [p for p in layer.parameters() if id(p) not in table_params and p.is_floating_point()]
def to_f32(layer, args, kwargs=None):
    with torch.no_grad():
        for p in _params(layer):
            p.data = p.data.float()
        for m in layer.modules():
            for bname, buf in list(m.named_buffers(recurse=False)):
                if buf.is_floating_point() and buf.dtype != torch.float32:
                    setattr(m, bname, buf.float())
def to_bf16(layer, args, output):
    with torch.no_grad():
        for p in _params(layer):
            p.data = p.data.to(torch.bfloat16)
    gc.collect()
for layer in layers:
    layer.register_forward_pre_hook(to_f32)
    layer.register_forward_hook(to_bf16)
dtypes = {}
for n, prm in model.named_parameters():
    dtypes[str(prm.dtype)] = dtypes.get(str(prm.dtype), 0) + prm.numel()
convert_s = time.time() - t0 - load_s
with torch.no_grad():
    logits = model(input_ids=torch.tensor([tokens], device=a.device)).logits[0, -1].float().cpu()
forward_s = time.time() - t0 - load_s - convert_s
with open(a.out, "w", encoding="utf-8") as f:
    f.write("format\tmemra-checkpoint-oracle-v1\n")
    f.write("engine\thf-transformers-fp32\n")
    f.write("numeric_class\tsource-weights-float32-accumulation\n")
    f.write(f"transformers_version\t{transformers.__version__}\n")
    f.write(f"torch_version\t{torch.__version__}\n")
    f.write("tokens\t" + ",".join(map(str, tokens)) + "\n")
    f.write(f"vocab\t{logits.numel()}\n")
    for i, v in enumerate(logits.tolist()):
        f.write(f"logit\t{i}\t{struct.unpack('<I', struct.pack('<f', v))[0]:08x}\n")
json.dump(dict(model=a.model, tokens=tokens, transformers=transformers.__version__, torch=torch.__version__,
               device=(torch.cuda.get_device_name() if a.device == "cuda" else "cpu"), threads=torch.get_num_threads(),
               tf32=(torch.backends.cuda.matmul.allow_tf32 if a.device == "cuda" else None), class_name=type(model).__name__, layers=layers_name,
               ngram_tables_kept_bf16=tables, converted_to_f32=converted, param_numel_by_dtype=dtypes,
               argmax=int(logits.argmax()), max_logit=float(logits.max()),
               seconds=dict(load=load_s, convert=convert_s, forward=forward_s)),
          open(a.receipt, "w"), indent=1)
print("oracle done", int(logits.argmax()), float(logits.max()), dtypes, flush=True)
