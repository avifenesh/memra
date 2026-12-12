# Qwen4-35B-A3B (`qwen4_moe`) on the RTX 5090 Laptop — onboarding lane, 2026-12-12

Branch `feat/qwen4-moe-5090` from `origin/main` c81d0c72be.

## Artifact (phase 0)

- `Avifenesh/Qwen4-35B-A3B-NVFP4`, the owner's quant: NVFP4 W4A16 routed experts (modelopt,
  per expert, no `input_scale`), BF16 dense, FP8 E4M3 n-gram table, NVFP4 MTP experts.
- Local copy `~/models/qwen4-35b-a3b-nvfp4` on the laptop; all 82 files pass the repo's
  `raw/sha256-manifest.txt`. Shards 1-45 are hard links to the Flare source directory
  (`~/models/qwen4-35b-a3b-flare/qwen4-35b-a3b-nvfp4-w4a16-bf16dense`, byte-identical by sha256);
  shards 46-61 (the n-gram table) and the configs came from the repo.

## Census (phase 1)

`raw/census-names.tsv` (name, dtype, shape; 95,849 tensors, 42.56 GiB) from `census.py`;
`raw/census.tsv.gz` adds bytes and shard file. By bucket: n-gram 19.07 GiB, routed experts
17.30 GiB, dense trunk + embeddings + lm_head 5.26 GiB, vision 0.83 GiB, MTP glue 0.10 GiB.

## Semantics source

transformers 5.27.0 `modular_qwen4_moe.py` (`raw/`) subclasses every `qwen4_exp` module and
overrides config defaults, the vision `out_hidden_size` (2048) and the load-time `mtp.*` skip
only. The pack therefore runs the `qwen4_exp` program on this checkpoint's own config.

Open risk: `qwen4_exp` itself changed upstream since the Flash-Next goldens (transformers
5.16.0.dev0, `research/qwen4exp-bringup-20260829/raw/modular_qwen4_exp.py`) — a 639-line diff
including the QSA indexer rewrite (`raw/modular_qwen4_exp-transformers-5.27.0.py`). Checkpoint
parity for this lane must take its goldens from 5.27, and any engine divergence it finds is
real until shown otherwise.

## Code

- `Arch::Qwen4Moe` (`qwen4_moe`/`qwen4_moe_text`), parsing the same `Qwen4ExpConfig`
  (`Arch::is_qwen4_family`); FusedQ attention gate; the qwen35 interval geometry table; the
  `qwen4_moe_vision` tower config.
- `qwen4_exp` census and contract take an `ArtifactLayout` (trunk and MTP expert dialects,
  `input_scale` presence, `NgramLayout`); the two Flash-Next layouts are unchanged.
- `model_packs/qwen4_moe`: `ARTIFACT_LAYOUT` plus the pack, `support: None`.
- `checkpoint_binding::bind_census` canonicalizes contract names (`canonical_hf_name`) for
  safetensors the way the census already does; idempotent for canonically written contracts.

## Gates

- `cargo test -p memra-gguf -p memra-cli`: green (memra-gguf 444 lib tests incl. the four
  `qwen4_moe` tests: tiny plan, artifact config geometry, alias resolution, exact census of all
  95,849 tensors plus contract bind). clippy `-D warnings` clean; `cargo check --workspace
  --all-targets` clean; `tools/check-support-states.py` passes.
- `memra model inspect ~/models/qwen4-35b-a3b-nvfp4 --against qwen4_moe` (bundle in
  `inspect/bundle/`): Config=passed, TensorCensus=passed, TokenizerTemplate=failed.

### Classified: TokenizerTemplate

The artifact ships no top-level `tokenizer.json`. Its native tokenizer is tiktoken
(`tiktoken.model`) with the Qwen4 chat-encoding protocol (`encoding_qwen4.py`); a
`tokenizer-compat/` directory carries `tokenizer.json` and a Jinja template "for backward
compatibility only" (README-tokenizer.md). Which one memra serves is phase-4 work.

## Next

1. Engine: `Qwen4ExpGpu` loads through `tensor_contract_for` with an `ExpertDialect`; it needs
   the layout API, the FP8 n-gram table with its tensor scale, and per-expert MTP experts.
2. Goldens from transformers 5.27 on this checkpoint, then checkpoint parity on the laptop.
3. n-gram table on SSD with a RAM cache; experts split VRAM/RAM to fit 24 GB.
4. Tether draft path once the final checkpoint lands.
