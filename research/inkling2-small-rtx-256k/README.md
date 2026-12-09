# Inkling-2-Small EXL3 3.17 bpw at 256K on one RTX PRO 6000 (work in progress, 2026-12-08)

Goal set by the owner: 8-bit KV, 256K context, two full 256K sessions resident, tok/s and TTFT measured on real prompts
up to the model's input size, coherence checked. This directory holds the scripts, kernel checks and results of the
first pass on the `rtx6000` instabox (1x RTX PRO 6000 Blackwell 96 GB, 144 GiB RAM, 44 vCPU, 200 GB 9p disk, gVisor).

## What was built (engine, `crates/memra-engine`)

| Change | Switch | Verified |
|---|---|---|
| Tensor-core EXL3 expert GEMM for prefill groups: the EXL3 lane layout is the m16n8k16 B fragment, so each lane decodes its 8 trellis states straight into two B fragments; f16 activations, f32 accumulation | `MEMRA_INKLING_EXL3_MMA=1` | `kt_exl3.cu` on a real expert plane: rel. RMS 1.85e-4 vs the CUDA-core kernel. Not faster yet (7-10 vs 14.5 TFLOPS on one group) |
| Tensor-core FlashAttention-2 prefill over Q8 KV with Inkling's rel-bias table, sink logit, causal + 1024 window | `MEMRA_INKLING_FA_PREFILL=1` | `kt_fa.cu` vs an f64 reference: rel. RMS 3.9e-4..4.7e-4 over full/offset/window/masked cases; ~27 TFLOPS |
| Split-K flash decoding over Q8 KV (GQA group of 6 heads shares each dequantized K/V tile; device-position aware for graph replay) | `MEMRA_INKLING_FD_DECODE=1` | `kt_fd.cu` vs f64 reference: max err 2e-7. 256K: **11.2 ms/step** for 8 global layers vs 27.9 ms (`online_q8`) and 361 ms (default) |
| Pinned host experts: tmpfs shard VMAs registered in place (no copy), disk experts preloaded hottest-first with O_DIRECT windows into pinned slabs | `MEMRA_INKLING_PIN_HOST_GIB`, `MEMRA_INKLING_PIN_PRIORITY_FILE` | 64 GB preloaded in ~37 s (1.7 GB/s) vs 0.33 GB/s through the mmap |
| gVisor page-cache control: shard pages touched through the mmap are released (MADV_DONTNEED) after uploads and after each prefill | always with the pin switch | memory stays flat; without it the box hung |
| Mixed waves: pinned spans DMA in place, only pageable spans are staged, read with O_DIRECT | with the pin switch | 8K prefill 444 s -> 225 s on the same layout |

## Measurements (real prompts, greedy, coherence read)

| Layout | Prompt | TTFT | Decode | Coherence |
|---|---|---:|---:|---|
| dynamic 70 GB VRAM cache, 56 GiB pinned, 2x256K q8 KV reserved | War and Peace 8,126 tok | 225 s | 0.57 tok/s (79 misses/step, ~1 GB/step from 9p) | passphrase found, coherent reasoning |
| static 69 GB VRAM set + 60 GiB pinned | same | 350 s | 0.74 tok/s (171 misses/step) | same |

## Why it is slow on this box: memory capacity

* Experts are 233.15 GB (48 x 384 x ~12.6 MB). With two 256K q8 KV caches reserved, the GPU holds ~69 GiB of experts.
* Host RAM: 38 GiB is taken by shards 25-29 in /dev/shm (the 200 GB disk is full); pinned budgets above ~60 GiB hung
  the box (gVisor, no OOM kill). So ~105 GB of experts can sit in pinned RAM.
* 233 - 69 - 105 => >= 59 GB (static layout) or ~128 GB (dynamic layout) of experts live only on the 9p disk
  (0.5-1.7 GB/s). Every prefill chunk (<= 8,191 rows, a 16-bit pair limit in expert-major prefill) touches nearly all
  experts, and decode misses that land in that tail cost tens of ms each.
* Compute is not the limit: decode GPU time is ~36 ms/step with profiler syncs; the CUDA-core EXL3 kernel already
  runs at ~14.5 TFLOPS.
* A layer-major "sweep" (all chunks through one layer before the next, tail read once per prompt) does not fit:
  Inkling-2 carries block-residual, prelude, bank and message states per row between layers (~270 KB/row, ~70 GB at 256K).

## Decision needed (hardware or model)

1. **2x RTX PRO 6000 instabox** (`--gpu pro6000:2`: 192 GB VRAM, ~288 GiB RAM): put the whole model in /dev/shm
   (247 GB), register it pinned in place (built here), run one engine per GPU or both sessions on one GPU with the
   dynamic VRAM cache. No 9p traffic at all; prefill per 8K pass ~3 s of PCIe + compute.
2. **Lower-bpw EXL3** of the same model (e.g. Mia-AiLab 2.35/2.55 bpw): fits the 200 GB disk, frees /dev/shm,
   shrinks the tail; quality must be measured on the customer's languages first.

## Research notes

`research-drafter.md` (MTP/drafter: K=1 MTP + utility gate is the only plus on offloaded MoE; this EXL3 checkpoint
ships no mtp.safetensors; n-gram prompt lookup exists in the engine), `research-arxiv.md` (prefill/expert-cache/KV
methods ranked), `research-docs.md` (NVIDIA/Linux guidance: pinned arenas, O_DIRECT, memlock, cgroup accounting).

## Reproduce

`fetch_shm.sh` (after any box restart), `mkpolicy2.py` / `mkprio_dyn.py` (placement), `lc_bench.py` (TTFT, decode,
coherence text), `kt_*.cu` (standalone kernel checks; compile with `-arch=sm_120a -I crates/memra-engine/cu`).

## Update 2026-12-08 (afternoon): Mia-AiLab EXL3 2.35 bpw, 8K tuning

The model on the box is now [Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw)
(KL 0.011 / top-1 96.7% / PPL +0.70% vs stock per its card). Its 173 GB of experts fit VRAM (static hottest set) + pinned RAM, so the
9p tail is gone. mel 3.17 bpw was removed from the 200 GB disk (re-downloadable; metadata in /data/workspace/bench/mel-meta).

Real prompts, q8 KV, 2x256K reserved, greedy, coherence read on every run (EN/FR/RU/HE/code/agent all coherent):

| config | C1 8K tok/s | C2 8K per session | C4 8K agg | notes |
|---|---:|---:|---:|---|
| static hint-proxy, 4 slots | 18.2 | 13.6 | - | 8K TTFT 15.6 s |
| + real routing ranking, FD window layers, 32 dyn slots, 113 GiB pin | 30.4 | 21.9 | 47.4 | |
| + borrowed KV slots, all sessions lend (`MEMRA_INKLING_LEND_ALL_SESSIONS`) | 31.2 | 23.7 | 59.1 | |
| max static set + lending | 32.0 | 22.5 | - | best C1 |

Long context on the same build: 256K C1 TTFT 612 s (429 tok/s), decode 13.7 tok/s; 2x256K both prefilled and decoding (19 agg); needle found at 8K-256K.

Tried and rejected: zero-copy decode table (62 ms/step, PCIe reads from kernels are latency-bound); next-token transition prefetch
(broke slot ownership, off); token-identity expert prediction (10-24% of misses at 4/layer); cross-layer co-occurrence (11-16%).
Pre-gating (next layer's router on this layer's input, `MEMRA_INKLING_PREGATE_PROBE`): top-8 recall 62-68%, top-16 78-83% — the basis for the next step (overlapped next-layer prefetch).

Pre-gated prefetch (`MEMRA_INKLING_PREGATE_PREFETCH=4`, private stream, pinned contiguous DMA): demand misses 54 -> 24 per C1 step,
but C1 31.2 / C2 23.5 per session / C4 57.0 — no speedup: at 8K the remaining step time is fixed cost (bf16 attention projections
~6 ms of 9.4 GB weight reads, 48 per-layer host round trips, ~1,200 launches without graphs), not miss latency.


## Final setup, 2026-12-09: Mia-AiLab EXL3 2.35 bpw

mel-bw 3.17 bpw keeps ~56 GB of experts on the 9p disk at any pin this box allows (233 GB of experts against ~68 GB of
VRAM and ~113 GB of pinned RAM), and even with zero disk reads it moves ~1.7 GB of experts per token. Mia's 178 GB fit
entirely (53.8 GB fixed in VRAM, 14.4 GB rotating decode slots, 119 GB pinned, 0 GB unpinned), so the work moved to Mia.
Full receipts, including what was tried and dropped: [FINDINGS.md](../inkling2-small-dflash2w/FINDINGS.md).

**Setup.** [mia-recipe.env](mia-recipe.env), policy [policies/policy_d32w.json](policies/policy_d32w.json) (the d32 fixed
set plus `decode_cache_seed_ids`: rotating slots start full), pin order [policies/prio_d32.json](policies/prio_d32.json).
Engine change: the decode request field `residency_bonus` (0..1, default 0) adds a bonus to the router's selection key of
every VRAM-resident expert, so near-tie picks stay on resident experts; routing weights still come from the unbiased
scores (cache-aware routing, arXiv 2412.00099 / 2611.28550). It is lossy above 0. Chosen value: **0.3**; 0 gives exact
routing per request. `MEMRA_INKLING_EXL3_DECODE_GATE_UP` is on by default.

**Speed, 8K prose (tok/s per session, total in brackets).**

| residency_bonus | 1 session | 2 sessions | 4 sessions |
|---|---|---|---|
| 0 (exact) | 31.97 | 21.27 (42.5) | 11.74 (47.0) |
| 0.1 | 38.10 | 30.60 (61.2) | 18.17 (72.7) |
| 0.3 (chosen) | 40.75 | 33.02 (66.0) | 21.80 (87.2) |
| 0.4 | 43.22 | 33.44 (66.9) | 22.23 (88.9) |

**Long context, 8-bit K/V, two 256K sessions resident (bonus 0.3 / exact).**

| Prompt | Sessions | TTFT | tok/s per session |
|---|---|---|---|
| 32K | 1 | 66 s | 40.21 / 34.28 |
| 32K | 2 | 65 s | 32.99 / 28.82 |
| 128K | 1 | 280 s | 38.21 / 31.18 |
| 128K | 2 | 280 s | 29.81 / 25.41 |
| 262K | 1 | 616 s | 34.05 / 28.75 |
| 262K | 2 | 612 s | 24.88 / 21.91 |

Raw: [results/lc_mia_c.jsonl](results/lc_mia_c.jsonl), [results/gu_all.log](results/gu_all.log), [results/gu_hi.log](results/gu_hi.log).

**Quality.** Teacher-forced top-1 agreement with exact greedy (8K prose / code, 192 tokens): 0.1: 94-95 %, 0.2: 90-93 %,
0.4: 87-94 % (the 8-row and 1-row exact paths themselves agree 96-99 %). Ten real tasks, up to 2,000 tokens each
(English, French, Russian, Hebrew, German, Spanish answers; Python executed against tests; arithmetic; JSON extraction;
a summary): all pass at bonus 0, 0.2 and 0.3; at 0.4 the English answer ran out of budget while word-counting its draft
([results/coherence2.json](results/coherence2.json), [coherence_lab2.py](coherence_lab2.py)). The 256K runs still find
the planted passphrase and the last chapter at every bonus.

**Measured and dropped (not landed).** Shipped DSpark drafter and a DSpark-seeded DFlash2-W with a rank-512 masked head
(8-row verify costs 4-5 plain steps: 18.2 vs 25.3 tok/s on prose); cache-only self drafting (CCAMoE style, 13-25 vs 30-32
tok/s); FP8 attention weights (quality fine, speed flat at every batch); pre-gate prefetch (slower; door removed, see
docs/FLAGS.md); a wider prefill upload slab (waves 2171 -> 286 per chunk, TTFT -3.5 %); larger prefill chunks (16K:
1105 s per chunk). Prefill (430-500 tok/s) is bound by its ~37,000 compute launches per 8K chunk; decode by a chain of
~1,150 small dependent kernels per token (GPU memory bus ~9 % busy, ~230 W).

**Receipt of the landed code** (commit e9baa53, gate/up on by default, [results/final_receipt.log](results/final_receipt.log)), 8K prose:
exact 32.11 / 21.21 / 11.71 tok/s per session at 1 / 2 / 4 sessions (46.8 total); bonus 0.3: 42.38 / 32.97 / 21.91 (87.6 total).

**Open.** Four sessions at 90 tok/s total (88.9 at bonus 0.4); exact-routing decode (32 tok/s at one session); TTFT.
