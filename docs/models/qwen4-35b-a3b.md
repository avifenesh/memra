# Qwen4-35B-A3B

Qwen's 35B-A3B mixture-of-experts (`qwen4_moe`), in native text bring-up.

| | |
|---|---|
| **Serving route** | Experimental `memra-server` Qwen4 worker, `POST /v1/completions` with `prompt_ids` for pre-rendered tokens |
| **Pack** | `qwen4_moe` uses the `qwen4_exp` program with its own config, artifact contract and tiny oracle |
| **Artifacts** | source `Qwen/Qwen4-35B-A3B`; [EXL3 24 GB](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB); [NVFP4 W4A16](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-NVFP4) (byte manifest banked; no revision pinned yet) |
| **Hardware** | RTX 4090 (24 GB) text runs, RTX 5090 Laptop kernel checks, RTX PRO 6000 Blackwell Max-Q fidelity runs |
| **Input** | text |

Support state: NativeReference on the tiny CPU text fixture. <!-- support: qwen4_moe-reference -->
NativeReference on the official BF16 checkpoint through the F32 reference executor. <!-- support: qwen4_moe-bf16-source -->

For a single-session EXL3 experiment, follow the [Tether HTTP setup](../../research/modelplan-onboarding-qwen4-exl3-20261215/TETHER.md#experimental-http-route).
The [RTX 4090 runs](../../research/modelplan-onboarding-qwen4-exl3-20261215/ADA.md) compare the two drafters in separate processes.
The [selector study](../../research/modelplan-onboarding-qwen4-exl3-20261215/SELECTOR.md) replays the recorded decisions on CPU.

## What is gated

- `memra model verify tiny --against qwen4_moe --out tiny` compares all 384
  main and MTP logits with the [pinned F32 oracle](../../research/modelplan-onboarding-qwen4-exl3-20261215/README.md#tiny-reference).
- [EXL3 MUL1](../../research/modelplan-onboarding-qwen4-exl3-20261215/README.md):
  config, tokenizer/template and physical tensor binding pass. The native executor
  reads the six-bit embedding, maps the eight-bit n-gram sidecar, keeps routed
  experts and the head packed on the GPU, and reconstructs dense projections.
  `MEMRA_Q4E_EXL3_TRUNK=bf16` trades precision for less device memory.

- Census of the NVFP4 quant (95,849 tensors, 42.56 GiB): the config-derived map reproduces every
  name, dtype and shape, and the pack's contract binds it. Per-expert NVFP4 routed experts without
  `input_scale`, NVFP4 MTP experts, a 128-shard FP8 E4M3 n-gram table with one F32 scale, BF16
  elsewhere ([`research/qwen4moe-5090-20261212/`](../../research/qwen4moe-5090-20261212/README.md)).
- NVFP4 `memra model inspect --against qwen4_moe`: Config and TensorCensus pass. TokenizerTemplate is a
  classified difference: the artifact's native tokenizer is tiktoken plus the Qwen4 chat-encoding
  protocol, and its `tokenizer.json` sits in a compatibility subdirectory.

## Limits

Checkpoint parity and the Serve gate [pass on the official BF16 source](../../research/modelplan-onboarding-qwen4-exl3-20261215/checkpoint-bf16/README.md). The F32 reference runner and Transformers F32 agree on the argmax and top 10 of the probe, 2.72e-5 apart at most. The band is twice Transformers' own CPU-GPU spread. On one GB10, `memra-server` passes all five serving cells on that source: streaming, turn reuse identical to a fresh prefill, concurrency, cancellation and a 6.5K-token second turn. Optimized rewrites are pending for every artifact.
The tiny gate covers neither packed weights nor long-context index selection.
The text worker interleaves sessions but decodes each separately. The
[four-row experiment](../../research/qwen4moe-5090-20261212/README.md#multi-session-batched-decode-2026-12-13)
changed four of 256 top predictions. Dynamic batching stays in the benchmark.
Vision and drafting on a full checkpoint remain experimental.

## Deeper sources

- Lane: [`research/qwen4moe-5090-20261212/`](../../research/qwen4moe-5090-20261212/README.md).
- Pack: `crates/memra-gguf/src/model_packs/qwen4_moe/`.
