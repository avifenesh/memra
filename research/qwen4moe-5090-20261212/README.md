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


## Engine: first checkpoint parity on the RTX 5090 Laptop (2026-12-12)

`Qwen4ExpGpu` loads the `qwen4_moe` pack: `tensor_contract_for_layout` with `ARTIFACT_LAYOUT`, the
FP8 n-gram table as `NgramTable::Fp8E4m3` (row = e4m3 x tensor scale, one f32 rounding), and a new
gate residency `LoadOptions::host_nvfp4_banks` / `--host-nvfp4-banks` (`BankHalf::HostNvfp4`:
trunk NVFP4 banks in host RAM, each routed expert's codes and scales uploaded per call into the
device arm's own `dequant_nvfp4_expert_f32`, so values equal the device-resident arm).

Goldens (`goldens/make-goldens-nvfp4.py`, log and meta in `goldens/`): transformers 5.27.0
`Qwen4MoeForConditionalGeneration` on CPU (bf16) over the SAME weights: the experts module
dequantizes this checkpoint's NVFP4 per routed expert (memra's host decoder chain, then bf16) and
the n-gram embedding gathers the FP8 rows x scale (then bf16); every other tensor loads from the
checkpoint, and an unbound parameter aborts. Tokenizer: `tokenizer-compat/`. 446 s on 12 threads.

Gate (`qwen4exp_real_gate --host-nvfp4-banks --goldens --prompts`, receipts `goldens/gate-out/`):
load 119.6 s, 13.5 GiB VRAM after load (24 GB card), f32 cache arm (golden pin).

- Final-logits argmax 10/10 on the probe. Per-layer wide-stream envelope grows smoothly with no
  layer-class step: max_abs 1.5e-2 at layer 0, 1.0 at layer 30, 2.2 at layer 39, exit mixer 4.0
  (ref absmax 85.5), logits 1.3 (ref absmax 20.3). The Flash-Next NVFP4 receipt for scale: logits
  6.4 against 19.5.
- Greedy 64-token chains: prompt 2 (`def fib`) 64/64; prompts 0, 1, 3 fork at steps 32, 5, 11,
  each into a paraphrase ("efficiently, we use" vs ", we can use"; "despite Sydney being the
  country's largest city" vs "which is the largest city"; a different note after the same
  translation). Near-ties between a bf16 forward and the f32 eager arm, not a semantic break.
- Prompts are at most 11 tokens, so the QSA indexer (budget 2048) selects every block: the
  transformers 5.27 indexer rewrite is not exercised yet. Long-context parity is open.

### N-gram table on the SSD (`--ngram-mapped`)

`LoadOptions::ngram_mapped` keeps the FP8 table in place in the checkpoint's shard files
(`NgramTable::Fp8E4m3Mapped`: the loader's `Arc<Mmap>` extents, advised RANDOM), so rows come
from the page cache or the SSD instead of a 19 GB anonymous copy. Same gate, same goldens
(`goldens/gate-out/*-ngram-mapped.*`): probe logits, every hidden record and all four greedy
chains are byte-identical to the in-RAM run; load 46.5 s instead of 119.6 s; 13.5 GiB VRAM.

## 24 GB serving layout (RTX 5090 Laptop, 2026-12-12)

Loading every expert onto the card OOMs: the loader uploads the f32 dense trunk and its bf16 twins
before `trunk_f32_diet` can free the f32 copies (13.5 GiB with no experts). Running the diet after
load does free 8.7 GiB, but the pool keeps it as holes between the twins (pool used 4.5 GiB,
reserved 13.2 GiB), and a layer's 134 MB expert-code block cannot reuse them, so promoting experts
afterwards OOMs too.

Two engine changes:
- `LoadOptions::diet_at_load` / `--diet-at-load`: `diet_layer` runs right after each trunk layer is
  built, so the next layer's f32 uploads reuse the freed blocks. VRAM after load 5.0 GiB (was 13.5).
  Same end state as `trunk_f32_diet` (now shared code).
- `Qwen4ExpGpu::promote_host_banks` / `--promote-experts <reserve MiB>`: host NVFP4 banks move to
  the card as `BankHalf::Nvfp4`, whole layers in layer order, while the budget allows; the rest keep
  the per-routed-expert upload. Same bytes, so values do not change.
- `qwen4exp_real_gate` prints default-mempool used/reserved around the diet and the promotion.

Ladder (`layout/`, real text ids from memra sources, serving cache defaults kvq q8_0/q5_1, idxq q8,
n-gram table mapped from the SSD, 2048-token prefill chunks, 64 decode steps per rung; untuned eager
wall clocks):

| experts on card | VRAM | decode 512 | decode 2K | decode 8K | prefill 2K->8K |
|---|---|---|---|---|---|
| 37/40 layers (reserve 3000 MiB) | 22.2 GiB | 51.9 tok/s | 35.4 tok/s | 37.2 tok/s | 37.5 s |
| 33/40 layers (reserve 4500 MiB) | 20.5 GiB | 44.0 tok/s | 31.6 tok/s | 31.1 tok/s | 33.2 s |
| 0/40 (host, per-expert upload) | 13.6 GiB | 14.0 tok/s | | | |

A host-resident layer costs about 0.85 ms per decoded token. An 8192-token prefill chunk OOMs beside
37 resident layers; 2048-token chunks fit.

Prefill is the gap: about 165 tok/s. nsys on the 2K rung (`layout/prefill-2k_*.csv`): 9.5 s of GPU
time, of which dense projections as bf16 matvecs `qmatvec_bf16w_f32` 41.5% (3,280 launches), QSA
attention `q4e_sdpa_blocklist_q8q5` 22.6%, routed experts as NVFP4 matvecs
`qmatvec_nvfp4_modelopt_sel_*` 20.5%, `gdn_scan_naive_f32` 10.4%. The eager arm runs prefill through
its decode kernels; none of it reaches tensor-core GEMMs yet.

## Next

1. Engine: `Qwen4ExpGpu` loads through `tensor_contract_for` with an `ExpertDialect`; it needs
   the layout API, the FP8 n-gram table with its tensor scale, and per-expert MTP experts.
2. Goldens from transformers 5.27 on this checkpoint, then checkpoint parity on the laptop.
3. n-gram table on SSD with a RAM cache; experts split VRAM/RAM to fit 24 GB.
4. Tether draft path once the final checkpoint lands.
