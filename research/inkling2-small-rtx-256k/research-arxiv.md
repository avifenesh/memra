# arXiv methods for memra: Inkling-2-Small EXL3 3.17 bpw, 1x RTX PRO 6000 (SM120), 256K x2

All arXiv IDs were checked against the arXiv API on 2026-12-08. Speedups are the papers' own numbers, measured on other models and hardware.

## Rough numbers that drive the ranking
- One expert is 3*4608*2304 = 31.9M params, about 12.6 MB at 3.17 bpw. One layer is about 4.8 GB, the model about 232 GB. About 145 GB is not resident, and a full sweep at about 50 GB/s pinned H2D takes about 3 s.
- Prefill: with a chunk of 256 or more tokens, practically every expert in every layer is hit. P(an expert is unused) = (1-8/384)^C, which is about e^-10.7 at C=512. So the cost of a prefill chunk is about one full weight sweep plus compute. 450 s for 512 tokens means the engine sweeps far more than once (per token or per small chunk), or it reads from disk.
- Compute is about 24 GFLOP per token for routed experts. At about 150 TFLOPS effective, one 3 s sweep hides about 16-20K tokens of compute. The 8 global layers at 256K causal cost about 6.7 PFLOP of attention.
- 8-bit KV is about 16 KiB per token for the global layers, so 256K is about 4 GiB per session; the sliding layers add about 80 MiB. Two full sessions need about 8.5 GiB. KV is not the VRAM problem; the expert cache is.
- Host RAM is tight. 145 GB is about 135 GiB pinned, out of 144 GiB. Any expert left on disk will set the floor for both prefill and decode.

## Ranked recommendations

### 1. Expert-major / layer-major chunked prefill with double-buffered layer streaming (largest impact)
- Idea: hold a large token chunk (8K-32K) in VRAM and work layer by layer. While layer L computes, stream layer L+1's missing experts into an alternating buffer. Group the tokens by expert, then run one grouped GEMM per expert, so each expert is loaded once per layer per chunk. Pick the chunk size so that compute covers the H2D time.
- Papers: MoE-Gen, module-based batching that collects tokens in host memory and sends big per-module batches, 8-31x throughput (2503.09716). MoE-Lightning, CGOPipe CPU-GPU-I/O pipeline plus a hierarchical roofline model to pick the policy, up to 10.3x (2411.11217). Klotski, an expert-aware multi-batch pipeline, up to 85x throughput (2502.06888). MoE-CORE, which stages complete expert layers in alternating buffers during prefill (2610.01950, Oct 2026). DuoServe-MoE, phase-split scheduling, TTFT up to 5.34x (2509.07379). Ostinato, which deduplicates cold uploads on long prefills and keeps one cross-layer static pool (2611.11533, Nov 2026). Mira reports TTFT 11.7x (2609.38090).
- What to expect here: 512 tokens should drop from 450 s to about 3 s (one sweep). 8K should be about 3-5 s. 256K should be about 60-90 s (8-16 sweeps that overlap compute and attention). This is an estimate, not a measurement.
- Difficulty: medium. You need a host-side token/activation buffer, a per-layer routing histogram, a grouped-GEMM launcher, 2 streams with events, and a layer double buffer of about 2 x 4.8 GB, taken from the expert cache during prefill.

### 2. Prefill kernels: EXL3 dequantized once per tile into FP8 MMA, plus FP8 attention
- Idea: after #1, long prompts become compute-bound. With 32K tokens there are about 667 tokens per expert, so trellis decode costs little once it is amortized over the M dimension. Decode the EXL3 tile into shared memory as FP8 or BF16, then run mma.sync. For the 8 global layers, use FP8 Q/K/V attention with smoothing.
- Papers: SageAttention2, INT4/FP8 with outlier smoothing, about 3x FA2 on RTX4090 (2411.10958). SageAttention2++ (2505.21136). SageAttention3, FP4 attention at 1038 TOPS on RTX5090 (an SM120-class GPU), 5x the fastest FlashAttention there (2505.11594). ThriftAttention, which keeps about 5% of blocks in FP16 to recover long-context quality (2605.23081). MXFP8 causality fix: shared block scales leak masked future tokens, use token-local scales (2611.36044, Nov 2026).
- Expected: about 1.5-2x on prefill compute.
- Difficulty: medium-high (custom kernels). FP4 attention carries long-context quality risk, so gate it with the 16-needle map.

### 3. Sparse prefill attention for the 8 global layers
- Idea: at 256K the global-layer attention is a third or more of TTFT. Block-sparse prefill selects KV chunks per KV group.
- Papers: CISA retrofits chunk-indexed sparse attention without training and was evaluated on Inkling-Small (2611.03200, Nov 2026). It reports core attention 11.7x faster at the end of a 1M prompt (8.6x with all overheads), and RULER within about 2 points. Note: the paper tested Inkling-Small, not Inkling-2-Small. XAttention, antidiagonal block scoring, up to 13.5x (2503.16428). FlexPrefill (2502.20766). MInference (2407.02490). Dual-Band Attention, 2.07x whole-model prefill (2612.01823).
- Expected: TTFT at 256K down about 25-35%. Negligible at 8-32K.
- Difficulty: medium. Requires quality gates, in the customer-language order.

### 4. Decode attention: split-KV flash-decoding over paged FP8 KV
- Idea: one 256K session has 8 KV heads, which gives only 8 CTAs on a GPU with about 188 SMs unless the sequence is split. Split the KV into chunks across SMs and merge with LSE, or use a stream-K style split. Use paged FP8 KV, apply the per-head scale folded into Q or the output, and put a ring buffer on the sliding layers (1024 window).
- Papers: FlashInfer, block-sparse/paged KV with a load-balanced scheduler, 28-30% lower long-context latency (2501.01005). LeanAttention, stream-K decode, 2.6x average and 8.33x at 512K over FA2 (2405.10480). FlashDecoding++ (2311.01282). PagedAttention (2309.06180). Fast 4-bit KV decoding: an instruction-budget analysis that shows how to fold dequant into loads (2611.30027). FOSCAR, affine folding of scales into the other operand (2611.09722).
- Expected: decode at 256K stays near the short-context rate. Without split-KV, global-layer attention alone can cost tens of ms per token.
- Difficulty: low-medium.
- Do not use FP4 KV (Dovetail 2612.04377, UltraQuant 2606.20474). KV is not the bottleneck, and the owner ruled out 4-bit KV.

### 5. Decode expert cache: static frequency pool, measured hit rate, marginal-value split
- Ideas:
  - Ostinato routes about 85% of DeepSeek-V4-Flash routes to one static cross-layer GPU pool and reports 1.8-2.2x over llama.cpp's expert cache (2611.11533).
  - SpecMD finds that MoE access does not follow LRU/LFU locality. Its Least-Stale eviction cuts collision misses up to 85x versus LRU (2602.03921).
  - WiSP: in single-stream decode the limit is PCIe, so prefetching competes with demand fetches. Instead, split VRAM between experts and KV by marginal latency per byte (MV-WSA), up to 2x versus static offload (2606.21868).
  - Bevy: prefetching can hurt once a cache exists (2611.04794).
  - Measure local routing consistency first (2505.16056). Replay methodology inflates recency policies by 27-29% (2608.07911).
- Expected: depends on Inkling's routing skew. Each 10 points of miss rate is about 480 MB per token, about 10 ms at 50 GB/s.
- Difficulty: low. Log routing traces from real content first.

### 6. Multi-session decode: runahead interleaving and expert-union batching
- Idea: with 2+ sessions, a request whose experts are resident runs ahead to later layers while the others wait for fetches. The scheduler batches ready requests per layer.
- Paper: Bevy, up to 1.55x over the best prefetching baseline and 3.46x over llama.cpp (2611.04794).
- Also: VAMP moves the HBM boundary between experts and KV at runtime (2609.13537).
- Also: when session A's long prefill runs a full-layer sweep, session B's pending decode tokens can join that sweep at no transfer cost. Their TPOT then becomes the sweep time, so time-slice prefill chunks against a TPOT SLO, as in DuoServe (2509.07379).
- Difficulty: medium.

### 7. Speculative decoding through the MTP head, sized by expert union
- Idea: verifying k draft tokens pays for the union of their experts. Pick the subtree that maximizes predicted throughput, not acceptance.
- Papers: SpecFit, 1.97x over vanilla EAGLE-3 with offloading (2610.15417). CCAMoE, drafting only from resident experts, up to 2.33x (2611.28550). Specter, 1.5x TPOT (2511.14102). SpecMoEOff, up to 2.5x (2508.21706). SP-MoE (2510.10302).
- Difficulty: medium, since the MTP head exists. Measure on real content.

### 8. Expert prefetch predictors (mixed evidence)
- Papers: pre-attention linear predictors, 93-97% accuracy, also covering layer 1 (2511.10676). ExpertFlow v2 with an adaptive horizon (2510.26730). Speculating experts / executing the predicted expert, -14% TPOT (2603.19289). Fate (2502.12224). ProMoE (2410.22134).
- Worth it only if PCIe sits idle during decode. WiSP and Bevy say it often is not.

### 9. CPU co-execution of cold experts (low fit)
- Papers: Fiddler (2402.07033), HybriMoE (2504.05897), DALI (2602.03495), Apto (2611.01859), adaptive assignment, prefill +52% (2610.23006), AdaOffload (2611.10219, evaluated on a Pro6000).
- Low fit here: it needs a CPU-friendly copy of the experts (EXL3 trellis is GPU-oriented), and host RAM has no room for a second copy. Revisit only if the host has a strong AMX CPU.

### 10. Tiered-precision expert copies (quality risk)
- Papers: HOBBIT (2411.01433), SliceMoE bit-sliced Matryoshka experts (2512.12990), PagedMoE prefix-compatible bitplanes (2611.03173), RapidMoE residual split, 3.5x decode / 2.1x prefill (2610.01265).
- A lower-bit resident copy for misses could raise the effective cache size. Owner sign-off is needed on quality.

## Notes specific to Blackwell SM120 (please confirm against the PTX ISA for sm_120a)
- SM120 (GeForce/RTX PRO Blackwell) has no tcgen05/TMEM and no wgmma. Tensor cores run through extended mma.sync, including FP8/FP6/FP4 and block-scaled MXFP8/MXFP4/NVFP4 with kind::f8f6f4 / mxf4nvf4. TMA is available.
- Kernels written for B200 (FA4, FOSCAR's tcgen05 path, MpFA 2609.33135, FP4 FA4 2609.04105, fixed-shift FA 2610.02229) do not port as-is. SageAttention3 (2505.11594), built on RTX5090, is the closest model for SM120 attention.
- Shared memory per block is about 99 KB, smaller than on Hopper or B200, which limits tile and stage counts for both the grouped expert GEMM and attention.
- PCIe Gen5 x16 is the single shared pipe for H2D. Prefill sweeps and decode misses compete for it, so priority-schedule it (two copy engines; keep decode misses on the high-priority stream).
- Pin all host expert memory and copy large (multi-MB) contiguous blocks. Lay experts out per layer contiguously so one layer equals one or a few DMA transfers.

## Suggested order
1, then 4, then 5 (routing trace), then 2, then 6, then 7, then 3. #1 alone should fix the "prefill is unusable" problem. #4 is needed for 256K decode. #5 and #6 decide decode tok/s at 2 sessions.
