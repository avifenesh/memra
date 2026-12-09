# Inkling-2-Small (EXL3 2.35 bpw) — Work in Progress

> **Work in progress.** Native single-card RTX PRO 6000 Blackwell (`sm_120a`) serving of Inkling-2-Small
> with 8-bit KV and two 256K sessions resident. No standing release gate yet.

Native EXL3 MoE engine (`inkling2-exl3`) for
[`Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw`](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw)
(178 GB) on one 96 GB RTX PRO 6000 Blackwell. Every expert lives in VRAM (53.8 GB fixed plus 14.4 GB of
rotating decode slots) or in pinned host RAM (119 GB); decode never reads the disk.

| | |
|---|---|
| **Status** | **Work in progress** (no standing release gate yet) |
| **Model** | [`Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw`](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw), 178 GB, 48 layers × 384 routed experts (`top_k=8`), Q8 keys and values |
| **Hardware** | One 96 GB RTX PRO 6000 Blackwell (`sm_120a`, PCIe Gen5) + 144 GiB host RAM (113 GiB pinned) |
| **Builds** | Source build (`sm_120a`), `cargo build --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3` |
| **Recipe** | [`research/inkling2-small-rtx-256k/mia-recipe.env`](../../research/inkling2-small-rtx-256k/mia-recipe.env) |

## Numbers (RTX PRO 6000 Blackwell, 96 GB, 2026-12-09)

Two 256K sessions are reserved with 8-bit K/V in every run. Real prompts (War and Peace excerpts with a
planted passphrase, Rust code), greedy decode. `residency_bonus` is a decode request field: 0 is exact
routing; above 0 the router prefers experts already on the GPU (cache-aware routing, lossy, see Quality).
The chosen serving setting is **0.3**.

### 8K prompts, tok/s per session (total)

| Sessions | Target | Exact (bonus 0) | Bonus 0.1 | **Bonus 0.3** | Bonus 0.4 |
|---|---|---:|---:|---:|---:|
| 1 | 40–50 | 32.1 | 38.1 | **42.4** | 43.2 |
| 2 | ≥ 20 each | 21.2 (42.4) | 30.6 (61.2) | **33.0 (66.0)** | 33.4 (66.9) |
| 4 | 90 total | 11.7 (46.8) | 18.2 (72.7) | **21.9 (87.6)** | 22.2 (88.9) |

### Long context, tok/s per session (total)

| Prompt | Sessions | Time to first token | Exact | **Bonus 0.3** |
|---|---|---:|---:|---:|
| 32K | 1 | 66 s | 34.3 | **40.2** |
| 32K | 2 | 65 s each | 28.8 (57.6) | **33.0 (66.0)** |
| 128K | 1 | 280 s | 31.2 | **38.2** |
| 128K | 2 | 280 s each | 25.4 (50.8) | **29.8 (59.6)** |
| 262K | 1 | 616 s | 28.8 | **34.1** |
| 262K | 2 | 612 s each | 21.9 (43.8) | **24.9 (49.8)** |

Prefill runs at 425–495 tok/s.

### Quality

- Teacher-forced top-1 agreement with exact greedy (8K prose / code): bonus 0.1 94–95 %, 0.2 90–93 %, 0.4 87–94 %.
- Ten real tasks up to 2,000 tokens (answers in English, French, Russian, Hebrew, German, Spanish; Python run
  against tests; arithmetic; JSON extraction; a summary): all pass at bonus 0, 0.2 and 0.3; 9 of 10 at 0.4.
- Both 256K sessions find the planted passphrase and the last chapter at every bonus.

### Measured and not used

Drafters (shipped DSpark, a DSpark-seeded DFlash2-W, cache-only self-drafting) were a net loss on this card:
an 8-token verify costs 4–5 plain steps. FP8 attention weights, pre-gate prefetch and larger prefill waves did
not speed decode or prefill. Details: [`research/inkling2-small-dflash2w/FINDINGS.md`](../../research/inkling2-small-dflash2w/FINDINGS.md).

## Build and run (recipe)

```bash
hf download Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw --exclude "assets/*" --local-dir /data/models/mia-2.35bpw
MEMRA_CUDA_ARCH=120a cargo build --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3
set -a; . research/inkling2-small-rtx-256k/mia-recipe.env; set +a
target/release/inkling2-exl3 --model /data/models/mia-2.35bpw 266240 8184 70000 2
```

The binary reads JSON-line requests on stdin (`prefill_sessions`, `decode_sessions`, `reset_session`) and
writes JSON events on stdout; the decode options, `residency_bonus` included, are listed in
[`mia-recipe.env`](../../research/inkling2-small-rtx-256k/mia-recipe.env).
[Layby](https://github.com/avifenesh/layby) drives this protocol for multi-user HTTP serving.

## What changed in this WIP branch

1. **Per-layer CUDA graphs & multi-session routing (`inkling2_gpu.rs`)**: Captures per-layer
   decode graphs when a layer has 0 expert misses and fixes `Route::reset()` for multi-session
   steps.
2. **Flat-BF16 shared-rows GEMM (`inkling2_bf16_shared_rows.inc`, `inkling2_gpu.cu`, `inkling2_gpu.rs`)**:
   Dispatches `m ∈ 2..=8` batched decode projections (`wqkv`, shared BF16 jobs) directly onto the
   flat-BF16 shared-rows kernel (`table == nullptr`).
3. **Zero-stall pinned host RAM cache & batched DMA (`wave_gather_copy.rs`, `wave_gather.rs`, `exl3.rs`)**:
   Replaces unpinned small-tensor allocations with a 64 MiB bump-allocated `PinnedSlabPool`
   (`malloc_host`, 64-byte aligned down to 1 byte), uploads each missed expert in a single
   contiguous DMA (`cached_contiguous`), and submits wave transfers via `cuMemcpyBatchAsync_v2`
   (~52 GB/s PCIe Gen5 H2D).
4. **Decode-only `HostRamCache` insertion (`exl3.rs`, `wave_gather_copy.rs`)**: Gates host-RAM
   cache insertion to decode steps (`rows <= 8`) so one-time prefill experts do not evict hot
   decode experts from the 90 GiB pinned RAM cache.
5. **Early H2D / Wave-0 compute overlap (`exl3.rs`)**: Issues `upload_deferred_retained` on the
   transfer stream before launching Wave 0 resident experts, overlapping PCIe H2D transfers with
   resident expert compute.
