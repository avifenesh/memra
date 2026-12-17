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

## Profiling the 24 GB layout, and the first tensor-core prefill path (2026-12-12)

Instruments (`layout/prof/`, `layout/prof/r2/`, `layout/pfgemm/`): one gpulock lease per suite,
ComfyUI stopped. `qwen4exp_real_gate --perf-ctl <ctl>:<ack>` enables an external
`perf {stat,record,c2c} --control ... --delay=-1` right after the ladder's state allocation, so
CPU counters cover prefill + decode only (the first suite's P1-P3 enabled before the load by
mistake; `r2/` are the scoped re-runs). nsys windows: `prof/nsys-window.py` (everything after
the last >= 100 MB HtoD). GPU clocks/power every 500 ms and turbostat beside each suite.

GPU (2K rung, nsys window 11.8 s, ncu on the hot kernels):
- Prefill seconds are 94-95% GPU-busy: kernel-bound, not launch-bound. Decode seconds are 50-55%
  busy: host-bound (24.5k HtoD = the 3 host-resident layers' per-expert uploads, 1,759 DtoH
  syncs, 75.8k tiny `axpy_rows_seq_f32` launches). 13.5 GiB of memsets in the window cost 10 ms.
- `qmatvec_bf16w_f32` at prefill shapes: L2 hit 99.4-99.7%, DRAM 0.3-2% - every weight row
  re-read from L2 once per token on CUDA-core FMA. `gdn_scan_naive_f32`: 32 blocks, occupancy 8%,
  IPC 0.26 (serial scan). `qmatvec_nvfp4_modelopt_sel_gu_silu_g_f32`: one block row per
  (token, expert) slot, L2 hit 75%, DRAM 28% - expert bytes re-read per slot.

CPU (scoped `r2/`): one P-core pinned at IPC 3.3 in libcuda + vdso clock_gettime (the driver
spin-waiting on syncs); E-cores idle; `host_route_softmax_topk`'s full sort ~2%; 25k major
faults (~100 MB, mapped n-gram rows), 25.7k context switches, 213 migrations. TopdownL1 on the
P-core: 55% backend-bound, 37% retiring. `perf c2c`: 5 local HITM loads in 104,320 records, no
remote - no false sharing on the host. `--blocking-sync` (CU_CTX_SCHED_BLOCKING_SYNC) gave no
prefill gain and decode 30.4 vs 28.5 ms: the spin stays.

Power and clocks: under load the GPU reports SW power cap (0x4) most of the time; SM clocks
1.9-2.65 GHz. Identical runs differ by ~20% in prefill seconds (9.1 vs 11.2 s at 2K) - future A/Bs
lock GPU clocks.

I/O, page cache: cold (drop_caches) vs warm changes the load (44 s vs 32 s, 24 GB read cold) and
not the 2K prefill (11.2 s both): with the table mapped, prefill is not I/O-bound.

Expert sharing (`pfgemm/expert-sharing.txt`, host-routed prefill trace of a 2,048-token chunk;
the single-card host route now calls `trace_moe_routes` - before this lane only TP2 and the
device-route audit did):
- 229/256 experts hit per layer on average, 72 tokens per hit expert (median ~27, max 1,903);
  the 16 hottest experts take 43% of slots, the 32 hottest 60%. A grouped per-expert GEMM has
  hundreds of tokens to amortize the hot experts' bytes over.
- Decode slots covered by the prompt's hottest experts per layer: top-64 79%, top-128 93.5%,
  top-192 99.1%. Per-expert residency (the hot 192 of every layer, ~13 GB) would serve ~99% of
  decode lookups across all 40 layers, where whole-layer promotion covers 37 layers.
- Decode reuse between consecutive steps 13-55% per layer; working set over 64 steps ~90 of 256.

`pfgemm` seam (`MEMRA_Q4E_SEAMS=pfgemm`, default OFF until a long-context golden): bf16-twin
projections at t >= 64 run as two cuBLASLt bf16 GEMMs on a split activation
(`q4e_bf16_split_rows`: hi = bf16_rn(x), lo = bf16_rn(x - hi); `memra_bf16_pp_gemm_pre_beta` with
beta 0 then 1). Interleaved off/on ladder (`pfgemm/`, 2048-token chunks; prefill seconds per rung):

| arm | 0->512 | 512->2K | 2K->8K | to 8K | prefill tok/s at 8K |
|---|---|---|---|---|---|
| off rep 1 | 2.8 | 8.3 | 37.9 | 49.0 s | 167 |
| off rep 2 | 2.0 | 6.9 | 33.8 | 42.8 s | 191 |
| on rep 1 | 1.1 | 4.1 | 21.3 | 26.6 s | 308 |
| on rep 2 | 2.2 | 5.6 | 25.9 | 33.7 s | 243 |

Decode unchanged (27-29 ms). The short golden prompts (<= 11 tokens) never reach t >= 64, so the
golden gate with pfgemm is byte-identical and says nothing about it: a 2,048-token golden is next.

Remaining prefill split after pfgemm: QSA attention, routed experts (per-slot matvec), the serial
GDN scan.

## Prefill tensor cores: pfgemm + pfmoe + pffa, gated by a 2,048-token golden (2026-12-12)

Long-context golden (`goldens/long-2048/`, `make-goldens-nvfp4.py --long-ids`): transformers 5.27 on
CPU over the same NVFP4/FP8 weights, the first 2,048 ids of `layout/ladder-ids.txt` (memra sources),
records cut to the last 64 rows (`logits_to_keep`), plus a 32-token greedy continuation; 376 s on 20
threads. `qwen4exp_real_gate` now compares a golden whose records hold fewer rows than the probe
against the same tail of ours (`out/`, the four arms and their probe logits).

| arm (all on the 24 GB layout) | argmax, last 64 rows | mean KL vs transformers | greedy fork | 2K prefill, greedy pass |
|---|---|---|---|---|
| matvec arms (all seams off) | 59/64 | 0.0367 | step 5 | 10.65 s |
| pfgemm | 59/64 | 0.0365 | step 5 | 6.33 s |
| pfmoe | 58/64 | 0.0328 | step 5 | 12.48 s |
| pfgemm + pfmoe | 60/64 | 0.0359 | step 5 | 3.76 s |
| pfgemm + pfmoe (bucketed) | 60/64 | | step 5 | 5.27 s (1.8 GHz locked) |
| pfgemm + pfmoe + pffa | 59/64 | 0.0394 | step 5 | 3.26 s (1.8 GHz locked) |

Every argmax miss is a near-tie of the bf16 golden: its top-1 margin is 0.000-0.375 logits (the bf16
logits move in 0.125 steps; one row is an exact tie). The seams keep the matvec arms' class.

Locked-clock A/Bs (`nvidia-smi -lgc 1800,1800`, `layout/ab-locked*/`, prefill seconds to 8K, 2048-token
chunks; decode 23.5 ms at 512 and 35 ms at 2K in every arm at this clock):
- matvec 56.1 / 49.3; pfgemm 32.6 / 32.5 (`ab-locked/`).
- pfgemm 39.5 / 32.8 / 39.5; pfgemm + pfmoe with bucketed GEMM rows 27.2 / 27.3 / 27.2 (`ab-locked2/`).
  Before bucketing pfmoe varied (33.9 / 27.2): one cuBLASLt plan per distinct expert row count.
- defaults (pfgemm + pfmoe) 34.1 / 27.4 / 27.2; + pffa 25.3 / 32.1 / 25.5 (`ab-locked3/`); pffa
  takes the 512->2K rung from 4.2 s to 2.4-2.5 s. Chunks whose rows drop blocks (past ~2,051
  positions) keep the block-list kernel, so the 2K->8K rung does not move.

Defaults now ON for all three seams (`MEMRA_Q4E_SEAMS=<name>=0` restores each). The short golden with the
defaults is byte-identical to the layout run (`goldens/gate-out/*defaults*`): below t = 64 nothing engages.

Core placement (`layout/ab-cores/`): pinned to P-cores, pinned to E-cores, unpinned - 27.3-34.1 s,
27.8-28.3 s, 27.3-34.1 s. Prefill is GPU-bound; E-cores cost ~2%.

Open: a bimodal slow mode, about one run in three in every arm and placement, always the same
signature (512 rung 2.1-2.3 s instead of 1.3-1.5 s; decode 25.2 / 36.8 ms instead of 23.5 / 35.0 ms
at 512 / 2K; 8K 32-34 s instead of 25-27 s). Not the seams, not core placement, not the memory clock
(P0 14,001 MHz throughout), not the promoted layer count (36 in every run). Candidate: device page
size of the promoted banks after the load-time diet churn.

## Masked FlashAttention past the indexer budget, the GDN chunked scan, and a 4,096-token golden (2026-12-12)

- `pfmoe` folds each expert's per-expert scale into the GEMM alpha (`memra_bf16_pp_gemm_pre_beta` now
  takes alpha and beta): the 128k `scale_f32` launches per 8K prefill are gone.
- Masked FlashAttention: `fa_prefill_f32_pp_body` gains a `MASK` template flag (default false: every
  existing instantiation compiles unchanged) and `fa_prefill_bf16kv_pp_mask` reads a per-query keep
  bitmap over key positions. `Engine::fa_prefill_masked` launches it; `qsa_forward` builds the
  bitmap from the same `RowSel` the block-list kernel reads when a prefill chunk's rows drop blocks.
  It rides the `pffa` seam (default ON).
- `gdnchunk` seam (default OFF): `q4e_gdn_split_qkv` + `l2_norm_pp` + `sigmoid_v` feed
  `Engine::gdn_scan_prefill` (the Qwen3.5 chunked WY kernels); same [nv, hv, hk] state layout.

4,096-token golden (`goldens/long-4096/`, 559 s on CPU with nothing else running; the first attempt
ran beside a GPU gate and the kernel OOM-killed the reference after the laptop swapped hard - CPU
references run alone from now on). The indexer drops blocks past ~2,051 positions, so this is the
first check of memra's QSA selection against transformers 5.27's rewritten indexer. The gate ran with
--promote-experts 8000 (one 4,096-token chunk with the f32 golden cache OOMs at a 3 GiB reserve):

| arm | argmax, last 64 rows | mean KL | greedy 16 |
|---|---|---|---|
| block-list attention (`pffa=0`) | 63/64 | 0.0099 | 16/16 |
| defaults (masked FA) | 63/64 | 0.0081 | 16/16 |
| defaults + gdnchunk | 60/64 | 0.0166 | 16/16 |

The single miss in the first two rows is an exact tie in the bf16 golden. gdnchunk's misses include a
0.625-logit golden margin, and its KL doubles at 4K while it was slightly better at 2K (0.0366 vs
0.0394, and 32/32 greedy): it stays opt-in until chunk size or accumulation precision is examined.

Locked-clock A/B (`layout/ab-gdnchunk/`, 1.8 GHz, prefill seconds to 8K; the binary already carried
masked FA under the defaults): defaults 20.5 / 13.6 / 13.4; + gdnchunk 9.9 / 9.8 / 9.8. Against the
matvec engine on the same clock (56.1 / 49.3) the defaults are ~3.7x and gdnchunk ~5.3x.

nsys at 8K with the earlier defaults (`layout/prof3/`, before masked FA): q4e_sdpa_blocklist 58% of
kernel time, gdn_scan_naive 15%, the pfmoe dequant/scale launches ~7%; 928k kernel launches and 296
GiB of memset traffic in the window (zero-filled scratch), GPU busy 66%.

## gdnchunk on by default: f32 chunk route at C = 64 (2026-12-12)

The 4,096-token drift of the first gdnchunk cut came from the shared chunked dispatch's bf16 MMA
K2-K5 forms (C = 32), not from chunking. With `MEMRA_GDN_MMA=0` the f32 chunk kernels crashed
(illegal address): their K4/K5 index q/k by value head and take no hk, so 16 K heads under 32
value heads ran off the planes. `q4e_gdn_expand_heads` expands the K heads with the scans' h % nk
map (exact), and the adapter calls `Engine::gdn_scan_chunked` with its own C = 64, so the route no
longer depends on the global `MEMRA_GDN_MMA` / `MEMRA_GDN_CHUNK` values other families read.

| route (4,096-token golden, last 64 rows) | argmax | mean KL | p90 | max |
|---|---|---|---|---|
| sequential scan, block-list attention | 63/64 | 0.0099 | 0.0286 | 0.108 |
| sequential scan, masked FA (previous defaults) | 63/64 | 0.0081 | 0.0351 | 0.090 |
| chunked, bf16 MMA, C = 32 | 60/64 | 0.0166 | 0.0596 | 0.282 |
| chunked, f32, C = 32 | 61/64 | 0.0114 | 0.0476 | 0.149 |
| chunked, f32, C = 64 (new defaults) | 62/64 | 0.0105 | 0.0537 | 0.100 |

2,048-token golden, new defaults: 59/64, KL 0.0405 (the earlier arms span 0.0328-0.0394; every miss
a near-tie). Greedy 16/16 at 4K.

Locked-clock A/B (`layout/ab-gdnf32/`, prefill seconds to 8K, fast-mode runs): sequential 13.4-13.5
(previous A/B), bf16 MMA C = 32 9.8, f32 C = 32 9.8, f32 C = 64 9.7-9.8: the f32 route costs nothing.
The slow mode hit 5 of the 8 runs in this A/B (defaults 19.1-19.2, MMA 15.3-15.5, f32 C = 32 15.7):
it adds ~0.8 s at 512 and scales with prefill length in every arm, which points at a run-level state
rather than any seam; it is the next item.

## The slow mode was the SSD-mapped n-gram table: ngprefetch (2026-12-12)

The bimodal "slow mode" (about +0.9 s at a 512-token rung, +5.7 s to 8K, +2.5 ms per decoded token,
in every seam arm) tracked the page cache, not the GPU: PCIe held Gen5 x8 in slow and fast runs alike
(`layout/slowmode/`, nvidia-smi dmon), and the GPU drew less power in slow runs (waiting). Memory
compaction did not change it; drop_caches + compaction made the next run slow (`layout/slowmode-compact/`).
Fault counts settle it (`layout/ngprefetch-faults/`, /usr/bin/time -v): a slow run takes ~73k major
faults, a fast one under 1k. Layer 2's PLE gathers 16 FP8 rows of 128 B per token from the mapped
table on one thread, so a cold row is a 4 KiB SSD read at queue depth 1. The run peaks at 52.6 GB RSS
on a 60 GB machine, so which rows survive in the page cache depends on what ran before - hence the
history-dependent bimodality (the earlier "cold vs warm prefill equal" note did not cover the n-gram rows).

`ngprefetch` (default ON): before the gather, `NgramTable::prefetch_rows` advises WILLNEED on the
chunk's distinct row pages (coalesced runs), so the kernel queues the reads together. Logits are
byte-identical (long-2048, `cmp`).

| prefill to 8K (s), decode at 512 (ms), locked 1.8 GHz | ngprefetch on | off |
|---|---|---|
| cold cache (drop_caches before each run, 3 pairs, `layout/ngprefetch/`) | 7.6-7.8, 23.5-24.0 | 12.7-12.9, 24.9-25.4 |
| warm, alternating (`layout/ngprefetch-warm/`) | 7.1-7.7, 22.9-23.7 | 12.7-12.9, 25.1-25.4 |

One thing stays unexplained: an off run right after an on run still takes the cold path (off-1 in
ngprefetch-faults, 73k major faults) while a second off run is warm (837). With the seam on, every
run lands on the fast side whatever the cache history.

## K and V both 8-bit, and split-K decode attention (fdec) (2026-12-12)

Owner: "i think we want kv both 8". The quantized QSA cache gains a V q8_0 form (`kvv8`, default
ON; `kvv8=0` keeps K q8_0 / V q5_1): `q4e_kv_append_q8q8_rows`, `q4e_kv_dequant_rows_q8q8`,
`q4e_sdpa_blocklist_q8q8`, all twins of the q8q5 kernels with the V decoder swapped.

Decode attention was the largest decode cost: decode grew from ~23 ms at 512 to ~35 ms at 2K and
stayed there (the indexer caps a row at ~2,048 entries), ~1.1 ms per QSA layer for ~2 MB of K/V
reads. The per-head kernels run 16 blocks per decode step, with serial per-thread dots, a
single-thread softmax and every GQA head re-reading the same rows. `fdec` (default ON) runs
decode/verify rows (t <= 64) as split-K: a block per (kv head, row, 64-entry split) serving the 8
heads of its group from one K/V read, warp-parallel dots and softmax, and a max-rescaled combine.

`gate_sdpa_fd` (qwen4exp_gpu_gate, `goldens/kv8-fdec/gpu-gate.tsv`): f32 split-K vs the block-list
kernel worst rel 2.2e-6; split-K and block-list q8q5 and q8q8 vs f32 on the dequantized rows
BIT-IDENTICAL over 65,536 values.

Goldens (last 64 rows; `kvq` in the seams keeps the quantized cache under --goldens):

| arm | 2,048: argmax, KL, greedy 32 | 4,096: argmax, KL, greedy 16 |
|---|---|---|
| f32 cache | 59/64, 0.0405, 5/32 | 62/64, 0.0105, 16/16 |
| f32 cache + fdec | 59/64, 0.0405, 5/32 | 62/64, 0.0105, 16/16 |
| K q8_0 / V q5_1 | 57/64, 0.0455, 0/32 | 63/64, 0.0091, 16/16 |
| K q8_0 / V q8_0 | 59/64, 0.0395, 32/32 | 61/64, 0.0132, 5/16 |
| K q8_0 / V q8_0 + fdec | 59/64, 0.0395, 32/32 | 61/64, 0.0132, 5/16 |

fdec leaves prefill logits unchanged (it only takes decode rows) and every greedy chain matches its
non-fdec arm. V8 against V5 is mixed on these single prompts (better at 2K, worse at 4K), all
inside the f32 cache's own band.

Locked-clock ladder (`layout/fdec/`, defaults now K8/V8): decode at 2K-8K 30.0-30.7 ms, with fdec
20.7-22.2 ms (~33 to ~47 tok/s); at 512 21.8-23.3 vs 19.1-21.2 ms. The K8/V8 defaults decode
faster than the earlier K8/V5 runs at 2K (30 vs 34-35 ms): q8_0 decodes more cheaply than q5_1.

## Decode profile and the host-layer expert cache (`hostcache`)

Decode profile at the locked 1.8 GHz clock (`layout/decprof/`): sync-bounded section shares over 16 steps per
rung (`out/ladder-decprof-sect.tsv`) and an nsys window over one warm 21-step round at 8K
(`qwen4exp_real_gate --profiler-window` now opens it on the ladder's deepest rung; stats in `st_*.csv`, the
`.nsys-rep` stays local). Per step at 8K:
- `moe.dequant` 25% of the attributed time, the largest section at every rung. The 3 MoE layers past the
  `--promote-experts 3000` budget keep their NVFP4 bank in host RAM, and each decode step uploaded all 8
  routed experts of each (72 uploads), dequantized them to bf16, widened to f32, scaled, and ran cuBLAS
  gemv per projection: ~2.3 ms of kernels plus ~2 ms of host-to-device copies and the allocations around them.
- Kernels add up to ~15 ms of a 22-24 ms step under nsys: bf16 trunk matvecs ~5.9 ms (lm_head 1.45 ms
  of it), hyper-connection stages ~2.2 ms, the device layers' grouped expert kernels ~2.0 ms (13.5 MiB
  per layer in 55 us: ~250 GB/s, a quarter of the card), QSA indexer + split-K attention ~1.2 ms, GDN
  step scan 0.4 ms.
- Host side per step: 28 device-to-host waits (routes of the host layers, the host indexer at the QSA
  layers, logits), ~290 uploads, ~600 pooled allocations, ~540 eager launches beside 67 graph launches.

`hostcache` (default 64 slots): per host layer a device LRU of routed experts. A miss uploads that
expert's codes and scales into a slot; hit or miss, the layer then runs the grouped NVFP4 kernels of
the device layers on slot ids, so a host layer computes exactly what a promoted layer computes. Slot
tables are allocated at load, right after promotion (324 MiB for 3 layers), out of the promote reserve.

Locked-clock ladder (`layout/hostcache/`, two interleaved runs per arm, ms per token at 512 / 2K / 8K):

| arm | run 1 | run 2 | 8K hit rate |
|---|---|---|---|
| `hostcache=0` | 20.8 / 22.6 / 21.9 | 20.9 / 22.5 / 21.7 | |
| 64 slots | 14.6 / 16.0 / 16.1 | 14.5 / 16.2 / 16.1 | 0.73 |
| 128 slots | 14.7 / 16.2 / 15.8 | 14.9 / 16.5 / 16.1 | 0.88 |
| 256 slots | 14.7 / 15.8 / 15.5 | 14.3 / 15.4 / 14.9 | 0.97 |
| `hostcache=0` (load-time build) | 21.0 / 22.3 / 21.5 | 20.7 / 22.6 / 21.5 | |
| 64 slots (load-time build) | 14.6 / 16.0 / 16.2 | 14.6 / 16.0 / 16.2 | |

About 45 to 62 tok/s at 8K. Most of the gain is the dropped dequant chain, not the hit rate: 64 slots
take nearly all of it for a quarter of the 256-slot bytes. Every arm's greedy continuations (106
tokens per rung) are identical to `hostcache=0`.

Goldens: 2,048 with `--promote-experts 3400` (36 layers promoted, 4 cached) 59/64, greedy 32/32 in both arms,
probe logits byte-identical (prefill does not take the cache), decode 22.0 -> 14.4 ms unlocked. 4,096
(`--promote-experts 8000`: 25 layers promoted, 15 cached, 1.6 GiB of slots) 61/64, greedy 5/16 in both arms
with the same fork, decode 40.1 -> 19.3 ms. At reserve 3000 the 2,048 goldens recorder, which prefills
all 2,048 rows in one chunk while recording every layer, ran out of memory with the slots in place (the
off arm peaks at 23.8 of 24.4 GB). The ladder's 2,048-row chunks to 8K fit. `qwen4exp_gpu_gate` passes
with the new seam in its table (`layout/hostcache/gpu-gate.tsv`).

With `hostcache` on (`layout/decprof2/`, same window): kernels ~13 ms of a 17.0 ms step under nsys
(16.1 ms without). bf16 trunk matvecs 5.9 ms move ~3.9 GB per token (~660 GB/s; lm_head alone is 1 GB);
grouped expert kernels 2.2 ms; hyper-connection stages 2.0 ms; 28 device-to-host waits per step remain.

## Host gaps: device indexer selection (`idxdec`), and three n-gram attempts that did not pay

GPU idle per step under nsys with `hostcache` on (`layout/decprof2/`, `gaps.py` over the sqlite
export): ~5 ms, mostly host work after 25 blocking readbacks. 20 of them were the QSA indexer: past the
2,051-token horizon each of the 10 QSA layers read back the index projection (host query norm + rope,
host pooled keys) and the top-k blocks (host position list).

`idxdec` (default ON) keeps decode rows on the device: `q4e_idx_dec_prep_q8`/`_f32` build the query
and the newly completed pooled key in the host twins' op order (rope cos/sin computed on the host by
its own arithmetic), the existing scorer and top-k select, and `q4e_idx_dec_positions` writes the
positions `fdec` reads. The host caches catch up lazily at the next host-path chunk.
`MEMRA_Q4E_IDXDEC_AUDIT=1` re-derives query, pooled key, blocks and positions on the host every row:
2,050 real-checkpoint rows at 2K and 8K bit-identical (`layout/idxdec/audit*.log`), the gate fixture
too once the q8 row stride matched the host's `div_ceil` (the audit caught a dim < 32 stride bug the
real geometry does not hit). Goldens with the audit on unchanged: 2K quantized cache 32/32, 2K f32
cache 5/32, 4K 5/16 (`goldens/long-*/out/*idxdec*`).

Locked clock (`layout/idxdec/`, 3 interleaved pairs, ms at 512 / 2K / 8K): off 14.6-14.7 / 16.1-16.4 /
16.1-16.4, on 14.6-15.3 / 15.6-16.4 / 15.7-16.1. 512 never engages the seam (its spread is run noise,
~0.6 ms); 8K is faster in every pair by 0.3-0.4 ms. Under nsys GPU idle drops from 5.0 to 2.5 ms per step
and readbacks from 28 to 8 (`layout/decprof3/`); nsys inflates each sync, so the plain-run gain is smaller.

The n-gram gather at the PLE layer is the largest gap left (~0.5-0.8 ms per step). Temporary timers
put it on the SSD reads: hashing ~8 us, advise ~100 us, gather ~50 us when rows are resident and
460-710 us when not. Three cold-cache A/Bs (`layout/ngearly`, `layout/ngtouch`, `layout/ngpar`) did not
help and were not kept: advising at step entry (no change), faulting rows on a helper thread at step
entry (+0.2-0.4 ms), and faulting the 16 pages concurrently on a 16-thread pool (faults took ~810 us
against ~570 us serial).

## Toward the engine bar: MTP spec, multi-row host cache, W8 dense trunk

The bar on this laptop (avifenesh/qwen4-flare-recipe README, same RTX 5090 Laptop, `engine_probe.py`,
sampled, 384 new tokens): short prompt 1 session 94 tok/s (Flare, BF16 dense) / 126 (Flare, MXFP8 dense)
/ 99-102 (llama.cpp, Q8 dense + MTP); 4 sessions 175 / 209 / 196-204, 224 for Flare W4A4.

MTP spec (`layout/spec/`, `--mtp --spec-ab 2x192`, 600-token code prompt, unlocked clocks): spec output
byte-identical to plain; acceptance 2.56-2.63 tokens per round at k=3. Verify of 4 rows cost ~2 plain
steps; the host-resident layers ran the per-expert dequant path for verify rows (`moe.dequant` 125 ms
per round, sync-bounded). `hostcache` now takes rows mode too (all rows' routed experts admitted at once,
the merged slot program), verify 53 -> 30 ms per round.

`trunkw8` (opt-in, `layout/trunkw8*`): the dense trunk's bf16 twins become planar q8_0 mirrors per row
window (1.73 GB freed), read by memra's q8_0 kernels with q8_1 activations; prefill rebuilds bf16 rows.
Locked 1.8 GHz, interleaved pairs (`layout/trunkw8p/`): 8K decode 17.4-17.6 -> 14.5-14.6 ms, 512 16.5 ->
13.6 ms (39 expert layers on the card instead of 37). Accuracy: decode rows vs bf16 mean KL 0.00042 over
256 steps, argmax 256/256 (`seamgate.log`; the kvv8 arm on the same instrument 0.00028); 2K golden vs
transformers mean KL 0.0378 (bf16 0.0395), argmax 57/64 (59/64). Off by default: bf16 dense is the
shipped format.

With W8 and all 40 expert layers on the card (reserve 2900, `layout/decprof4/`): kernels ~12.8 ms of a
15.6 ms step under nsys at 1.8 GHz; GPU idle ~2 ms per step. A memory-clock lock (`nvidia-smi -lmc 14001`)
moved decode by <=3% (`layout/memclock/`): decode is not bound by the memory clock. Expert-kernel shapes
(`selgroup`, `layout/selgroup/`): no shape beats the default beyond run-to-run spread (~1 ms).

Unlocked clocks (as the recipe measured; `layout/unlocked/`, `layout/sampled*/`, 600-token code prompt, 384-256
new tokens, `trunkw8`, MTP head drafting): plain decode 82-85 tok/s; greedy spec k=1 114-118, k=2 100-107,
k=3 90-92 (byte-identical to plain); SAMPLED spec (temp 1.0, top_p 0.95, top_k 20) k=1 89-97, k=2 83-91.
The sampled verify now samples from a device top-k per row (`logits.topk`, `e.topk_rows`) instead of
reading back [t, 248320] logits and partial-sorting them on the host. A 3-row verify costs ~1.5 plain
steps, close to its byte ratio (dense weights once, routed experts per row). `hcw` (warp-per-row hyper
gate stage 1) and a front-loaded W8 row kernel (`q4e_w8_matvec_rp`, bit-identical to `qmatvec_q8_0_mmvq_rp`,
default) moved decode by <=0.3 ms.

Prefill (`layout/prefillprof/`, `trunkw8`, 2,048-token chunks): per chunk `moe.pfmoe` 38-46% (~23 ms per layer: a
per-expert dequant + GEMM chain, ~1,500 launches per layer), the host router 16-18% (full [t, 256] logits read back,
host softmax/top-k), `hyper.read` 7-15%, the SSD n-gram gather 7-9%. Prefill chunks now route on the device and read
back only ids and weights (`route_topk_device`, the decode path's program): 2K->8K 6.3 -> 5.2 s. Router audit over 79,344
routed rows: identical expert sets, weights within 5 ulp of the host twin; 2K golden mean KL 0.0382 (host-routed 0.0378).

`pfgroup` (default ON): prefill MoE through cuBLAS grouped GEMMs (TF32 inputs, f32 accumulate; cuBLAS has no grouped
bf16-in/f32-out form). `moe.pfmoe` 877 -> 641 ms per 2,048-token chunk, 8K prefill 7.1 -> 6.4 s; 2K golden mean KL 0.0367
(split-bf16 0.0382), argmax 57/64. What is left of it is mostly materializing dequantized experts (~3 GB of f32 writes per
layer); a fused NVFP4 grouped kernel would remove that.

Cooled measurements (`layout/cooled/`; each rep starts with the GPU at or below 60 C; unlocked, balanced profile, AC; GPU
drew ~145 W with memory at 14 GHz in these reps, where the recipe reports ~94 W for its runs and earlier warm suites here ran
~113 W with memory held at 9 GHz by thermal slowdown): `trunkw8` + MTP k=1, 600-token code prompt, 384 new tokens:
SAMPLED 115.0-116.3 tok/s (3 reps), plain decode 95.4-96.1, greedy spec 125.6-126.4. Warm back-to-back suites read 15-20%
lower. The laptop's charger dropped AC under load several times this session; reps taken on battery are discarded.
A k=1 round: 2-row verify 14.8 ms (1.36 plain steps; verify rows run eager, decode steps graph-captured), MTP draft 0.76 ms.

## Sampled single session past 126 (2026-12-13)

- FP4 decode table in shared memory (`q4e_sel_g_body`, `q4e_gu_g_body`): Nsight showed the gate+up kernel at 23% achieved occupancy, 30% DRAM, 11.75 cycles/issue; the per-thread e2m1 table indexed by nibble lived in local memory. Bit-identical (`qwen4exp_gpu_gate` byte compares pass, `layout/smemtab/gpu-gate.tsv`). Locked decode 512/2K/8K 11.9-12.2 / 13.0-13.1 / 12.9-13.0 -> 11.6 / 12.4-12.6 / 12.2-12.3 ms.
- Sampled verify top-k through `topk_rows_warp` (k bucket 32 for top_k 20). Same drafted/accepted counts as the old path (207 rounds, accept_hist 30,177).
- `hcsplit` (stage-1 hyper-gate split into a norm+inject kernel plus a batched matvec): 0.3-0.5 ms slower, KL 0.00020; not kept (`layout/hcsplit`).
- New gate flag `--spec-sampled-tokens N`: the sampled run alone, no plain/greedy arms before it.
- Cooled sampled reps (card at or under 60-62 C before each, AC online, MTP k=1, trunkw8, hostcache=192, 600-token code prompt, 384 tokens, temp 1.0 / top_p 0.95 / top_k 20): **136.4, 135.0, 136.0 tok/s** (`layout/cooled/s1{a,b,c}.log`). Flare speed (MXFP8) on the same laptop: 126; Flare quality (BF16 dense): 94.
- Earlier sampled figures (108-120) were the third arm of a plain/sampled/greedy run, on a card already warmed by the first two.

## Multi-session batched decode (2026-12-13)

`decode_batch_topk`: one token per session, B rows through the row-wise ops (hyper gates, MoE rows program, exit mixer, lm_head + warp top-k), each session's state through pointer tables (GDN conv + scan, PLE conv) or per-session calls (QSA KV append, indexer, split-K attention). Gate: `--batch-sessions B --batch-tokens N` (sampled temp 1.0 / top_p 0.95 / top_k 20, per-session seeds; session i drops its first 37*i tokens of the 600-token code prompt), `--batch-kl` (teacher-forced logits vs single-session `decode_step`).

| Step (4 sessions, cooled, performance profile) | ms/step | aggregate tok/s |
|---|---|---|
| per-session mixers, first working version | 27.6 | 145 |
| batched GDN projections | 23.6 | 170 |
| hc MT kernels templated on rows (bit-identical) | 22.4 | 178 |
| GDN conv/scan per session in one launch each | 20.4 | 196 |
| batched PLE (one upload, device gate) | 19.4 | 206 |
| batched QSA projections | 18.3 | 219 |
| bgw: batch stage-1 gate kernel | 17.35-17.81 | 224-231 |
| bgw: + batch stage-3 gate kernel | 16.78-17.32 | 231-238 |

- Balanced profile (the competitor table's ~94 W setting; gpulock without --perf), 384 tokens: 4 sessions 225.1 / 218.2 tok/s aggregate; 1 session sampled MTP k=1 132.1 / 132.1 tok/s (`layout/balanced`).
- Quality: 1 session through the batched path is identical to `decode_step` (KL 0, 64/64). 4 sessions: mean KL 0.0023, argmax 252/256 (bgw on); 0.0028, 249/256 with the bit-identical MT kernels — the 4-row kernels' sum order. A one-ulp change in the PLE gate's exp alone moved the path by KL 0.002 (the device gate now takes exp in double).
- Negative: threaded PLE gather (thread start cost > overlapped SSD reads), 4 rows per block with register-held activations in stage 1 (2.64 vs 1.55 ms/step under nsys), promoting 38-39 expert layers instead of 36 (no change), warp-row NVFP4 expert kernels `moew` (batch 17.6-18.2 vs 17.2-17.3 ms, single session 114.5 vs 131.1 tok/s; KL 0.00015) — removed.
- Nsight on the expert gate/up kernel at 4 sessions: 90 us, 318 GB/s (45% DRAM), 96 registers, 37% achieved occupancy, L1 65% busy.

## Prefill at 30k (2026-12-13)

- Balanced profile, real-content ids (memra Rust sources, `layout/ladder-ids-140k.txt`): 30720-token prefill 31.3 s at 2048-token chunks, 25.1 s at 4096 (6144 and 8192 OOM: the indexer materializes [chunk, t_kv] f32 scores, ~1 GB at 8192 x 30k). Plain decode at 30k 11.5 ms (87 tok/s).
- `pfw4` (default on): prefill MoE from NVFP4 tiles on bf16 mma.sync (`q4e_moe_w4a16_gemm`), replacing the f32 dequant slab + TF32 grouped GEMM. 30k: 22.8-23.4 s. 2K golden KL 0.0382 (TF32 0.0367).
- 30k profile with pfw4 (nsys, ~21 s of kernels): indexer scoring `qsa_index_score_f32` 4.6-5.2 s, MoE GEMM 3.5 s (~18 TFLOPS: rows per expert segment vary, f32-accumulate bf16 MMA), masked FA prefill 2.8-3.1 s, H2D 2.7 s (the 4 host-resident expert layers uploaded per chunk), dense trunk GEMMs ~2.5 s, hyper-connection kernels ~1.5 s.
- Gap to the published 30k TTFT (Flare W4A4 6.7 s, MXFP8 8.1 s): ~3x. Next levers: tensor-core indexer scoring without the [t, t_kv] matrix, block-sparse FA over the indexer selection, host-layer expert uploads overlapped on a copy stream.

## Prefill at 30k, round 2 (2026-12-13)

Balanced profile, 4096-token chunks, real-content ids. Each step interleaved or repeated, 30k continuation tokens compared.

| Change | 30k prefill | Quality |
|---|---|---|
| start of round (pfw4 v1) | 22.8-23.4 s | 2K golden KL 0.0382 |
| idxgemm: GEMM-form indexer scores | 17.7 s | 41/41 continuation tokens identical |
| masked FA skips KV tiles no row keeps | 17.3 s | bit-identical (gpu gate fixture-longatt) |
| plewarm: next chunk's n-gram rows faulted in on threads | ~17.6 vs 17.95 s | no numeric effect |
| pfhi: one bf16 plane for prefill dense GEMMs | 16.0-16.1 s | KL 0.0344, 58/64 |
| pfw4 kernel: 128x128 tiles, ldmatrix | 14.1-14.2 s | KL 0.0344 |
| host-resident expert layers through pfw4 staging | 12.7-13.0 s | KL 0.0344, 59/64 |
| warp-per-token inject gate at prefill | 12.7-12.8 s | KL 0.0307, 59/64 |
| indexer query prep on threads | 12.6-12.7 s | bit-identical |

Section profile at 30k now (sync-bounded, ~12.8-13.5 s): MoE prefill 3.8-4.1 s, masked FA 3.0-3.3 s, hyper read 1.2 s, GDN conv/scan 1.1-1.2 s, GDN proj 0.75-0.84 s, indexer host 0.77 s. The masked FA reads close to the dense causal cost: a 64-query tile's union of indexer selections covers most KV tiles.

## 30k decode (2026-12-13)

- Plain greedy 30k (ladder, 4096-token prefill chunks, balanced): 11.1 ms/token with decode graphs, 10.7 ms without (2K: 9.9 / 9.7) — 89.7 / 93.1 tok/s.
- MTP at 30k (1024-token chunks, hostcache 64-128 to fit the draft): k=1 sampled 89.8-91.9 tok/s, acceptance 0.68-0.71; k=3 78.4-78.8 tok/s (acceptance 0.41). Speculation nets ~0 at depth: acceptance drops from ~0.85 (600-token prompt) and the t=2 verify costs ~1.5 plain steps.
- Verify rows now use the device indexer selection (audit clean; greedy MTP = plain greedy 64/64 at 30k). No measurable speed change: the host selection path was not the bottleneck.
- hostcache 192 does not fit beside the MTP draft at 30k; 128 fits, no change.

## Batched sessions: one attention launch (2026-12-13)

- `q4e_sdpa_fd_partial_q8q8_tab`: the batched step runs every session's split-K attention row in one launch through K/V pointer tables (per-session launches had ~18 blocks each). Performance profile, 4 sessions x 256: 15.55 / 15.60 ms per step, 257.2 / 256.3 tok/s. Batch KL 0.00225, argmax 253/256.
- Balanced profile (the competitor table's setting), 384 tokens, cooled, AC on: **4 sessions 254.6 / 251.3 / 253.8 tok/s aggregate** (Flare W4A4 224, MXFP8 209, SGLang 182); **1 session sampled MTP k=1 129.3 / 129.2 tok/s** (Flare MXFP8 126). Receipts `layout/balanced/`.
- Later-turn TTFT on a 30k context, single session (gate `MEMRA_GATE_TURN_TOKENS` + `--prefill-prof`): 64 tokens 231 ms, 256 tokens 349 ms, 1024 tokens 880 ms. The published cell (engine_probe `turns 4:8000:3`) is 4 concurrent conversations over 8K documents with the previous answer replayed; not comparable without a server.

## Prefill attention alternatives at 30k (2026-12-13, negative)

The indexer at 30k selects 4-token blocks, so a 64-query tile's union of selections covers nearly every KV tile; the masked FA tile skip saved ~0.5 s only.
- Block-list attention kernel at prefill shapes (pffa=0): qsa.sdpa 70.3 s.
- Split-K sparse kernel (q4e_sdpa_fd_partial, FDEC_MAX_T raised, rows sliced by 1024): qsa.sdpa_fd 3.47 s vs masked FA 3.0-3.3 s.
Neither kept. Per-query sparse attention on CUDA cores costs what dense tensor-core FA costs here.
- fp16 operands + fp16 MMA accumulation per 64-wide K step for pfw4 (seam pfw4h, removed): 30k prefill 12.3-12.4 vs 12.6-12.9 s, but the 2K golden overflows (KL NaN, argmax 0/64). Not safe for these activations.
- int8 tensor-core prefill GEMMs on the resident trunk q8_0 slabs (activations q8 per 32, seam pfi8, removed): 30k prefill 12.1-12.2 vs 12.5-12.7 s, but 2K golden KL 0.0475 / 56 of 64 vs 0.0307 / 59 of 64 and the 30k continuation moves at token 11. Not kept.
- FP8 re-quantized prefill MoE (owner allowed re-quantization "if its manage to stay high quality"): e4m3 activations per 32-block, weight tiles rounded to e4m3 with a power-of-two scale per 32-block, mma.m16n8k32 e4m3 (seam pfa8, removed). 30k prefill 11.8-11.9 s both arms (no gain: the per-block conversion offsets the MMA rate), 2K golden KL 0.0484 / 55 of 64 vs 0.0307 / 59 of 64, 30k continuation moves at token 11. Fails the quality bar; with the int8 result (0.0475) 8-bit prefill activations cost ~0.017 KL on this checkpoint.
- Deferred residual write (pwfuse): each plane += block_out * inject folded into the next read gate (stage 1 applies it on read, stage 2+3 stores the plane; 79 of 80 write launches per token gone, PLE layer 2 flushes). Bit-identical (426-token 30k continuation identical, gpu gate 40 PASS) but 115.5 / 115.4 / 115.4 tok/s vs 115.5 median baseline: neutral, removed. Router top-k by rank (one barrier instead of k rounds): router audit clean, 115.1 / 114.9, neutral, removed. Launch count is no longer what bounds the 30k step.
- Batched decode at B=1 on the 30k prompt: 11.34 ms/token (plain 10.7-11.1): no single-session gain from the batched path.

## 4 sessions x 30k (2026-12-13)

Batch bench on four 30k real-content prompts (sessions offset by 37 tokens), prefills in turn at 2048-token chunks, then batched sampled decode of 384 tokens each. Four 30k states (~670 MB each) only fit with promote reserve 6600 MiB (28 expert layers on the card) and hostcache 48. Balanced profile.
- TTFT per session: 13.3 / 29.2 / 46.3 / 63.3 s (median of four ~37.7 s); published best 23.6 s (SGLang), 27.3 s (Flare W4A4).
- Probe aggregate (completion tokens / wall incl. prefills): 20.4 tok/s; published 45 (W4A4), 35 (SGLang). Batched decode itself: 31.1 ms/step, 129 tok/s aggregate.
- The cell is prefill-bound: ~63 s of serial prefill for 123k tokens.

## 30k decode, launch and latency work (2026-12-13)

Plain greedy decode at a 30k fill (ladder, 4096-token prefill chunks, balanced profile, graphs off). Every change checked by 30k continuation identity (106 tokens) and qwen4exp_gpu_gate; indexer changes also by the idxdec audit.

| Change | ms/token | tok/s |
|---|---|---|
| start of round | 10.7 | 93 |
| split-K chunk 64 -> 32 keys | 10.1-10.4 | 96-99 |
| exact early exit in the indexer radix top-k | 10.0 | 100 |
| warp-per-block indexer scores (bit-identical) | 9.8 | 102 |
| one activation-quantization scratch in w8_matvec (771 -> 69 allocs/step) | 9.4 | 107 |
| one quantization per multi-projection | 9.2 | 108 |
| hyper-gate stage 2 folded into stage 3 | 9.1-9.2 | 109 |
| one launch for all windows of a multi-projection | 9.0 | 111 |
| indexer top-k on 1024 threads | 8.9 | 112 |
| indexer score with q/k staged in smem | 8.7 | 115 |

3-rep baseline of the committed build: 115.2 / 115.5 / 118.1 tok/s (median 115.5). Published 30k decode: Flare W4A4 117, MXFP8 128.
Negative or neutral: device PLE gate in decode (no gain, continuation moved at token 11), stage-1 rows per block 1 or 2, MT gate kernels at t=1 (slower), top-k scores in smem (neutral), decode graphs on (113.4 / 115.9, neutral). MTP k=1 at 30k still loses (107 vs 112 plain, acceptance 0.62).

## Tether v4 at 30k: verify cost decides (2026-12-13)

Tether v4 (`~/models/qwen4-tether-v4`, step 2100): 5-layer block drafter, block 8, cross-attends target KV of layers 11/19/27/35/39 in a 1024 window. Validation expected tokens per cycle 4.04 overall, 3.56 at 4K+ context (greedy slot accuracies; sampled acceptance is lower).
Verify cost at depth (`--verify-cost-probe 5x6 --verify-cost-depth 30720`, p600 prompt cycled, hostcache off, reserve 4800 so more experts on host than the decode receipts): t=1 16.7-17.3 ms, t=4 40.9-46.9 ms (~2.5x t=1), t=8 63.8-68.9 ms (~3.9x t=1). Scaled to the decode receipts' 8.7 ms step, an 8-row verify costs ~34 ms and a 4-row ~22 ms.
Estimate (greedy acceptance, the optimistic case): block 8 -> 3.56 / (~34 ms verify + ~1 ms draft) ~ 102 tok/s; block 4 -> ~2.45 tokens / ~23 ms ~ 107 tok/s; plain 115.5. Tether does not win the 30k decode cell on this engine until a multi-row verify costs close to one plain step; the short-prompt cells are already won without it. Port not started on that basis.
Short context (same probe, p600, no depth pad): t=1 7.8 ms, t=4 16.0 ms, t=8 25.9 ms (a verify row costs ~2.6 ms more each: routed experts are read per row). Tether block 8 at its validation acceptance (4.04 tokens per cycle, greedy): 4.04 / (25.9 + ~2.5 ms draft: 1 GB drafter + an 8-row lm_head) ~ 142 tok/s; block 4 ~ 2.5 / 18.5 ~ 137 tok/s. The existing MTP head already does 142.5 tok/s greedy (k=1, same prompt) and 129 sampled. A Tether port does not beat the in-engine MTP on this engine at any measured depth while multi-row verify scales with the row count; port not started.
Side finding: `--spec-ab` / greedy-prompt gates prefill the whole prompt un-chunked (t=30720 GDN slabs ~1 GB) and OOM at 30k; 30k spec runs must use the ladder path (`--ladder-spec`).

## Multi-row verify at 30k and MTP decode (2026-12-13, later)

Instrument: `--ladder-vcost t1,t2,..` prices verify chunks on the ladder's own state after the 30k prefill (decode residency: promote reserve 3200, hostcache 192), exact and vfuse arms (`MEMRA_VCOST_ARMS`), 12 timed chunks per t plus a sync-bounded section split. The standalone `--verify-cost-probe` above ran a worse residency (hostcache 0, reserve 4800): t=8 66 ms there against 29 ms here, so the Tether estimates above were too pessimistic.

Verify chunk at 30k, exact arm (ms, median of 12):

| build | t=1 | t=2 | t=3 | t=4 | t=8 |
|---|---|---|---|---|---|
| start (a9e4b8d70c) | 8.41 | 13.29 | | 18.03 | 29.05 |
| gdnmt + hyper-gate stage 1 one barrier per row | 8.43 | 12.76 | | 16.45 | 26.38 |
| stage-1 rows per block 4 | 8.40 | 12.48 | | 16.27 | 25.83 |
| q8twt (compile-time-T rows_tw) | 8.43 | 12.25 | | 15.96 | 24.74 |
| w8t (q4e_w8_row over T columns) + stacked multi_t + stage-1 prefetch | 8.42 | 11.49 | 13.36 | 14.98 | 24.88 |

What the t=2 chunk costs on top of t=1 (nsys, 4K rung, kernel deltas per chunk before w8t): dense trunk W8 +0.5 ms plus 351 extra launches, hyper-gate MT stages +0.63, routed experts +1.0 (the union of two tokens' experts, bandwidth-bound), GDN +0.3; GPU busy 81% of the wall. Every change is bit-identical per column to the t == 1 decode program (gpu gate: gdnmt and w8t oracles, hc-diet MT oracle; 40 PASS).

MTP k=1 at 30k (`--ladder-spec 1 --ladder-spec-sampled S`, 1024-token co-prefill chunks, hostcache 128, 384 tokens, balanced profile, temp 1.0 / top_p 0.95 / top_k 20):

| build | seed 7 | seed 11 | seed 13 | mean |
|---|---|---|---|---|
| q8twt | 130.8 | 132.7 | 127.4 | 130.3 |
| + hcwarm 128 | 132.0 | 134.9 | 129.8 | 132.2 |
| + w8t, multi_t, stage-1 prefetch (687dc15f0d) | **137.1** | **140.8** | **135.0** | **137.6** |

| + FR-Spec draft trim (`--draft-trim q4e-ranks-ogblend-32768.txt`) | **140.8** | **152.2** | **138.6** | **143.9** |
| + trim + `--spec-defer` | 141.6 | 149.3 | 141.5 | 144.1 (neutral) |

Published 30k decode: Flare W4A4 117, MXFP8 128. Acceptance 0.76-0.87 (sampled). The trim fix: with `trunkw8` the lm-head bf16 twin is a resident placeholder, so `build_draft_trim` gathered rows out of a 256-byte slab (cudarc unwrap panic); it now dequantizes the trimmed rows from the q8 mirror and makes the trimmed head resident q8 (draft-only; the verify chunk stays full-vocab). Greedy k=1 at 30k: 149.2 tok/s, acceptance 0.91. Greedy spec k=1 and k=3 = plain greedy for all 128 tokens at 30k.
Negative: MTP k=2 (122.8 / 132.8, acceptance 0.51-0.59) and k=3 (106.2, 0.40) lose to k=1; `--spec-defer` OOMs at 30k (full-vocab chain table beside hostcache 128); stage-1 rows per block 8 = 4.
hcwarm: the slow stretches in a 384-token run move with the seed (seed 7 slow first ~100 tokens, seed 13 around 100-200), so most of the spread is the sampled text, not warm-up; warming the hostcache from the last prefill chunk is worth ~1.5%.

Tether v4 with these costs (sampled acceptance not measured; greedy validation 3.56 tokens per cycle at 4K+): block 4 needs ~2.3 accepted tokens per cycle at t=4 (15.0 ms) + ~2.5 ms draft just to match MTP k=1; block 8 at t=8 (24.9 ms) needs ~3.6. The in-engine MTP head is the better drafter on this engine at 30k; a Tether port is not justified on these numbers.


### Short prompt, prefill attention, 120k (2026-12-13/14)

Short prompt, 1 session, sampled MTP k=1, 384 tokens, balanced (the `layout/balanced` protocol, p600 prompt): 147.7 / 149.6 tok/s on 687dc15f0d (was 129.3), **155.4 / 158.0** with the draft trim. Published: Flare MXFP8 126.

Masked prefill attention at 30k (`fa_prefill_bf16kv_pp_mask`, 80 launches per 30k prefill): ncu on one late chunk (29 ms): 8.3% occupancy (78 KB smem, 255 registers, 1 CTA/SM), memory pipe 64% (L1/smem; DRAM 0.6%), issue slots 11%. Changes (each bit-identical, continuation 426/426 vs the baseline):

| change | qsa.fa_mask (prefill-prof, 30k) |
|---|---|
| start | 3262 ms |
| keep word per row per tile (was one global read per score) | 2324 ms |
| fah2: two heads of a KV group per CTA share the K/V tiles | 2212 ms |
| keep bitmap: block word masks, rows on host threads, no i32 copy | 1884 ms |

Plain 30k ladder prefill 12.6 -> 11.4 s. The kernel itself is ~1.3 s of the 1.9 s; at ~45% of the f32-accumulate MMA peak, the next step would be f16 P@V accumulation (an accuracy-class change at 30k keys, not taken).

120k: `launch_q4e_kv_dequant_rows` put t_kv on grid.y and failed every prefill past 65,535 rows (CUDA_ERROR_INVALID_VALUE); it now launches row ranges. The MTP draft's workspace reserved [capacity, hidden] f32 for four planes + the embed slab (1.25 GB at 30k, 5 GB at 123k, the 120k spec OOM); it now reserves the rows of the call. Plain 120k (1024-token chunks): prefill 86.3 s, decode 103.2 tok/s. MTP k=1 + trim at 120k (promote reserve 4800, hostcache 96): prefill 91.8 s, decode 110.9 tok/s, acceptance 0.725. Published 120k: TTFT 28.4 s, decode 115.

30k prefill trace (nsys, 4096-token chunks): kernels 9.1 s; host-to-device copies 41.3 GB in 4.95 s (8.3 GB/s on a Gen5 x8 link): the 4 host-resident layers upload every routed expert on every chunk, one expert at a time on the compute stream.

pfcache (host-layer prefill MoE stages cached experts device to device and admits each chunk's most frequent experts): 30k plain prefill 11.6 -> 11.4 s with 2 host layers (bit-identical, continuation 426/426). The host banks are fully page-locked (load line `bank_pinned`), so the ~8.3 GB/s upload rate is the link, not pageable staging. q8q8 masked prefill attention dequantizes straight to bf16 (no [t_kv, kv_dim] f32 intermediates). 30k MTP k=1 + trim on this build: 138.5 / 146.6 / 137.0. 120k MTP still OOMs at a 64K fill with promote reserve 3200 / hostcache 128 (4800 / 96 runs, 110.9 tok/s).

Generalized to the engine (owner 2026-12-14: "everything you build and can be generalized to larger paths of memra do so"): `Engine::q8_rp_rows_t` (verify-width W8 over any planar q8_0 mirror: `q4e_w8_matvec_rp_t` for in_f 1024/2048/4096, each column bit-identical to the single-row `qmatvec_q8_0_mmvq_rp`; `qmatvec_q8_0_rows_twt` otherwise; `MEMRA_W8T=0` off) now serves the generic `matvec_bf16_via_q8_mirror_t` walk as well as qwen4; `Engine::gdn_scan_step_multi` (multi-token GDN step with rewind snapshots); `Engine::fa_prefill_masked_bf16kv`; the qwen4 dequant launchers use the shared `grid_yz_row_blocks`.

## Serving route: qwen4exp_serve (2026-12-14)

**Historical build.** The [four-session comparison](#multi-session-batched-decode-2026-12-13)
found different logits from solo decode. The integrated HTTP worker keeps
each session on the solo program, including when a peer arrives or leaves.
The multi-session rates below apply only to the original batched worker.

`crates/memra-server/src/qwen4exp_serve.rs`: the qwen4_moe checkpoint served through memra-server's OpenAI routes (`MEMRA_MODELS=qwen4=<dir>`), measured with the recipe's own harness (`qwen4-flare-recipe/harness/engine_probe.py`, llama.cpp-source corpus, sampled 1.0/0.95/20, 384 tokens). Sessions hold a state plus a restorable point (`Qwen4ExpGpu::snapshot`/`restore`) at the start of the last prompt's final turn header (`<|im_start|>`; the template's generation prompt opens `<think>`, which a later turn renders differently), so a later turn restores and prefills only the new tokens. One step: prefill calls up to one chunk of tokens across prefilling sessions, then one decode for every generating session (batched top-k when several; device top-k when one). The tokenizer comes from `tokenizer-compat/` (memra-tokenizer fallback when a checkpoint has no top-level tokenizer.json). Fixes found on the way: per-session workspace held at chunk size (now a decode-sized reserve, prefill slots shed after each chunk), session capacity without room for later turns (+4096 positions), the batched attention's split limit 64 (a row past the indexer budget needs 65 of 32; now 128 like the single-row path), short prefill chunks (2..63 tokens) on per-row bf16 trunk rebuilds and the naive GDN scan (now the W8 rows kernels in 8-column groups and the multi-token step; 38 tokens at 8K 159 -> 105 ms).

Harness, one rep each, MEMRA_Q4E_PROMOTE_RESERVE_MIB=2400 (all 40 expert layers on the card), MEMRA_Q4E_PREFILL_CHUNK=2048: short 1 session TTFT 0.27 s, 119.5 tok/s; 4 sessions aggregate 221.9 tok/s; turns 4:8000:3 later-turn TTFT median 0.33 s (turn 2) and 0.28 s (turn 3), cached_tokens = the previous prompt. Published later-turn TTFT 0.26-0.33 s (SGLang).

1. Decode is ~15.7-16.1 ms at 8K. Left: the bf16 trunk matvecs (~5.9 ms), the n-gram SSD reads at the
   PLE layer (~0.5-0.8 ms of GPU idle per step; concurrent faults on the mapping do not overlap, so the
   next attempt is reads that do not go through the page fault path, e.g. pread or io_uring on the shard
   files), the device layers' grouped expert kernels at ~250 GB/s (~2 ms), hyper-connection stages
   (~2 ms), and the host-layer route readbacks (3 per step).
2. Tether drafter path once the final checkpoint lands.
