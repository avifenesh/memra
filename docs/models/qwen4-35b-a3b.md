# Qwen4-35B-A3B

Qwen's 35B-A3B mixture-of-experts (`qwen4_moe`), in bring-up for the RTX 5090 Laptop. It has no
serving surface.

| | |
|---|---|
| **Serving route** | none |
| **Pack** | `qwen4_moe`, support `None`: it runs the `qwen4_exp` program (transformers 5.27 subclasses every module) on its own config; no record claims the family |
| **Artifacts** | source `Qwen/Qwen4-35B-A3B`; NVFP4 W4A16 quant [`Avifenesh/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-NVFP4) (byte manifest banked; no revision pinned yet) |
| **Hardware** | RTX 5090 Laptop (24 GB) target |
| **Input** | text |

Support state: bring-up only, not yet NativeReference. <!-- support: none; not NativeReference -->

## What is gated

- Census of the NVFP4 quant (95,849 tensors, 42.56 GiB): the config-derived map reproduces every
  name, dtype and shape, and the pack's contract binds it. Per-expert NVFP4 routed experts without
  `input_scale`, NVFP4 MTP experts, a 128-shard FP8 E4M3 n-gram table with one F32 scale, BF16
  elsewhere ([`research/qwen4moe-5090-20261212/`](../../research/qwen4moe-5090-20261212/README.md)).
- `memra model inspect --against qwen4_moe`: Config and TensorCensus pass. TokenizerTemplate is a
  classified difference: the artifact's native tokenizer is tiktoken plus the Qwen4 chat-encoding
  protocol, and its `tokenizer.json` sits in a compatibility subdirectory.

## Limits

Not certified: any forward pass, checkpoint parity (its goldens must come from transformers 5.27,
whose `qwen4_exp` code differs from the Flash-Next goldens), the tokenizer and template, MTP or
other drafting, vision, long context, batching, and any performance or memory claim.

## Deeper sources

- Lane: [`research/qwen4moe-5090-20261212/`](../../research/qwen4moe-5090-20261212/README.md).
- Pack: `crates/memra-gguf/src/model_packs/qwen4_moe/`.
