# DFlash2-W on Inkling-2-Small (mel 3.17 bpw), rtx6000 — measurements

Date: 2026-12-08. Box: 1x RTX PRO 6000 (96 GB), 144 GiB RAM (gVisor), /data 9p 196 GB. Model: mel-bw/Inkling-2-Small-EXL3-3.17bpw rev 16555f40, q8 K/V, 2x256K reserved.

## Why speculation pays on this box
Expert union over K consecutive decode tokens, real routing traces (en/ru/code, 199 steps, mel static set policy_m32):

| K | experts/token/layer (of 8) | off-GPU loads/token |
|---|---|---|
| 1 | 8.00 | 206-226 |
| 2 | 6.6-6.9 | 176-198 |
| 4 | 5.4-5.8 | 151-171 |
| 8 | 4.4-4.7 | 127-144 |
| 16 | 3.5-3.8 | 105-118 |

## Verify cost (8K prose, all proposals accepted)
- Existing `verify_greedy` request (prefill expert path): K=1 266 ms, K=2 507, K=4 837, K=8 1425 (178 ms/token): no expert sharing, slower than decode.
- New multi-row spans through the decode schedule (decode slots + lending + direct DMA), replayed tokens: K=1 50 ms, K=2 99, K=4 175, K=8 276 ms (34 ms/token).

## mel memory reality
- Experts 233 GB; VRAM static ~51 GB; tmpfs shards 49 GB; pins <= ~72 GiB (AnonPages ceiling ~122 GB incl. shm): ~56 GB of experts stay on 9p.
- 9p first read 0.57 GB/s; the host caches recent reads (second read 9.6 GB/s for a shard read ~50 GB earlier, evicted after ~120 GB).
- Decode at 8K: C1 3.7 tok/s, C2 6.2-6.9/session, C4 1-2.3/session. Prefill of an 8K chunk ~175 s (staged reads of the 9p tail at ~0.44 GB/s).

## Drafter data
`gen_taps.py`: real chat (UltraChat), code (Magicoder), multilingual (Aya fr/eu/ru), packed to 8184 rows; taps of layers 5/23/41/48 (plan tap indices 0,3,6,7) as fp8 e4m3 + per-row scale, target greedy next ids. ~45 tok/s on mel.


## 2026-12-08 evening: span verify exactness, drafter data limit, cache-only self draft

### Span verify (decode path) is exact
`spec_lab.py`, mel 8K prose, MEMRA_INKLING_VERIFY_PREFIX_COMMIT=1: K4 and K8 with all proposals right, and K8 with 60% per-proposal survival, all reproduce plain greedy decode token for token. (Timings from that run are not usable: it ran plain decode without the tuned expert schedule, 1851 ms/token.)

### DFlash2-W from scratch: data-limited
- Taps: 638K tokens dumped (taps 5/23/41/48, fp8), 508K train / 122K eval rows, 5 shards in /dev/shm.
- svd_init: rank 512 holds 29.6% of the 32K-row unembed energy (rel. Frobenius error 0.84): the base readout needs training, not just the SVD.
- Training (441M params, batch 2x4x4096 rows x 64 anchors, ~1400 blocks/s on the RTX PRO 6000): eval AL 1.49 at step 500, **1.54 at step 1000**, then down (1.50 at 2000) while train top-1 reached 80%. Memorization: 0.5M tokens is ~1000x less than DFlash-class drafters are trained on, and the dump runs at ~45 tok/s.
- The shipped DSpark (mtp.safetensors) puts most of its tap weight on layers 29 and 35 (fuse_weight softmax rows, e.g. 0.49 and 0.55 on tap 5), which the 4-tap dump did not include. A DSpark-seeded DFlash2-W (`dspark.py`, arch `dspark_w`) is ported and tested (parity with oMLX to 8e-7) and needs an 8-tap dump.

### Cache-only self draft (CCAMoE, arXiv 2611.28550, 21 Nov 2026) on mel
Engine: `draft_resident: K-1` on a one-session `decode_sessions` greedy-decodes K-1 tokens with every layer's selection key raised by +100 for its VRAM-resident (fixed) experts; routing weights still come from the unbiased scores; position, parity, conv histories, displaced sliding rows and biases are restored; then `span_verify` checks [anchor, drafts]. No drafter weights, no training data. PIN 52, policy_m32c, 8K prompts, tuned schedule (decayed_visit_retained_wave + overlap gather):

| prompt | mode | committed/cycle | draft ms | verify ms | tok/s | exact |
|---|---|---|---|---|---|---|
| prose | plain decode | 1 | - | 450 | 2.02 | - |
| prose | K4 | 3.13 | 101 | 1151 | 2.49 | yes |
| prose | K8 | 4.27 | 226 | 515 | 5.10 | yes |
| code | plain decode | 1 | - | 333 | 2.74 | - |
| code | K4 | 3.69 | 105 | 226 | 10.38 | yes |
| code | K8 | 6.38 | 243 | 1064 | 5.04 | yes |

- Drafting costs ~32 ms/token (the no-miss decode floor). Acceptance is high because 55.7% of routing mass is resident (CCAMoE reports 4.75/8 at 31% residency).
- Verify time swings 226-1151 ms with the cache state: it is I/O-stall bound (9p tail and host cache). Next: hint prefetch, i.e. the router run a second time during drafting with the original bias gives unbiased picks; the non-resident ones are faulted in by background threads while drafting continues (`draft_warm`).

### Related work read
- CCAMoE (2611.28550): cache-only drafting, residency bias, draft length from routing disturbance, routing hints drive prefetch. 2.33x over the best offload baseline on RTX 4090.
- SpecFit (2610.15417): choose the verified subtree by reward / (b_n + beta * expert-union size); +7-22% over cached EAGLE-3 on Qwen3-30B-A3B with an A100 PCIe and host experts.
- MoE-SpeQ (2511.14102), SP-MoE (2510.10302), SpecMoEOff (2508.21706), DraftExpert (2607.24434): drafter- or routing-driven expert prefetch for offloaded MoE.


## 2026-12-08 late: back to Mia (owner: if routing around is the path, use Mia)
- mel cannot reach the targets losslessly on this box: ~1.7 GB of non-resident experts per token even with zero disk caps C1 near 20-25 tok/s; speculation barely cuts that (K8 verify needs ~1000 distinct non-resident experts per cycle). Lossy cache-aware routing would be needed, so Mia (2.35 bpw, 178 GB on disk) replaced mel on the box.
- Mia layout (ready event): fixed 5724 experts 53.8 GB, rotating decode cache 14.4 GB (32 slots x 48 layers), weights total 75.9 GiB, full KV q8 on demand (2 x 256K = ~9.3 GB when grown), driver free after load 15.3 GiB. Pinned RAM 119.23 GB, **unpinned 0 GB: no disk reads**.
- Baseline (decayed_visit_retained_wave, policy_d32, PIN 113, 8K): C1 29.38, C2 20.21/session (40.4 agg), C4 11.60/session (46.4 agg); misses 69 / 132 / 298 per step.
- Warm start (policy_d32w: decode_cache_seed_ids = next 32 most frequent non-fixed experts per layer): slots full from step 0 (1536/1536), first 8 steps 39 ms; steady state C1 30.15, C2 20.27, C4 11.75 (47.0 agg). Steady-state slots were already full; the cost is ~68 RAM-to-GPU expert copies per token.


## 2026-12-09: Mia end-to-end with the shipped DSpark drafter (8K, single 256K session, PIN 95, MIB 65500)
- Offline acceptance of shipped DSpark on Mia 8-tap taps (4096 anchors): AL 2.99, slot accept 0.68/0.41/0.28/0.21/0.16/0.13/0.11; without Markov head AL 1.40. Window variant (--global-ctx 4095) 2.98: no difference.
- dspark_w (DSpark trunk + rank-512 masked readout) fine-tuned on 0.3M tokens: eval AL 2.21 (step 250), 2.24 (500), then 2.11 (2000): below the shipped DSpark, overfitting. Stopped.
- Sidecar loop (torch DSpark on the same GPU, 4.9 GiB; engine span_verify returns taps of verified rows): prose plain 25.3 tok/s, spec 18.2 (committed 3.22, draft 24.5 ms, verify 130.6 ms); code plain 26.8, spec 27.7 (committed 4.76, verify 148.5 ms). Spec output NOT identical to plain greedy at 160 tokens (first differing token 98 prose, 56 code). Earlier self-draft runs were exact only to 48 tokens: unresolved whether this is near-tie numerics (K=1 vs K=8 shapes) or a defect.
- Verify of 8 rows costs 130-150 ms (~4-5 plain steps of ~33 ms): break-even needs >4.5 committed per cycle; the drafter is a minus at 8K on Mia today.
- Not kept: the 8-tap shards and the dspark_w checkpoint were deleted from /dev/shm to free RAM (AnonPages guard kills at 122 GB with the sidecar + pinned experts).


## 2026-12-09: Mia tuning, cache-aware routing, long context (8-bit KV, 2 x 256K sessions reserved)
Setup: Mia 2.35 bpw, policy_d32w (rotating slots warm-seeded), PIN 113 (0 GB unpinned, no disk reads), MEMRA_INKLING_EXL3_BF16_BLOCKS=1 (lossless, 3.07 GB saved), decayed_visit_retained_wave + overlap_gather_grouped_resident_first, MEMRA_INKLING_VERIFY_PREFIX_COMMIT unused here.

### Where a decode token goes (profiled, 8K, 1 session, ~36-40 ms synced)
attention 13.6 ms (QKV+gate 4.95, output proj 2.4, rest 6.3), expert gate/up 8.0, down 2.9, act 1.7, pre-MoE 1.6, router 1.3, head 1.3, expert copy stalls 4.8-11 ms (the variable part). Dense weights are BF16 (14 GB); attention projections run at 1.1-1.35 TB/s, i.e. bandwidth bound. Host-to-GPU pinned copies measure 42-57 GB/s (PCIe 5 x16), so 650 MB of misses per token is ~14 ms of copy, partly hidden. Lossless levers measured: BF16 blocks -1.3 ms compute (QKV 4.95->4.25, wo 2.40->2.03, head 1.29->1.04); pre-gate prefetch (24/step) cut demand misses 69->29 but total copies rose and decode got slower (37.2 vs 33 ms): not used. FP8 attention would save ~3.5 ms more (not implemented).

### Cache-aware routing (lossy): residency_bonus = +b on the selection key of VRAM-resident experts (weights from unbiased scores)
8K, tokens/s (C1 / C2 per session / C4 per session, C4 total) and quality on real prompts (192 tokens, teacher-forced top-1 agreement with exact greedy; prose / code; bonus 0 itself is 99.0 / 96.4 because 8-row and 1-row paths differ numerically):

| bonus | C1 | C2 each | C4 each (total) | misses C1 | agreement prose / code |
|---|---|---|---|---|---|
| 0 | 31.3 | 21.4 | 11.6 (46.4) | 68 | 99.0 / 96.4 |
| 0.02 | 33.0 | 23.2 | 13.5 (54.1) | 57 | not run |
| 0.05 | 34.4 | 26.1 | 15.2 (60.8) | 46 | 95.8 / 96.4 |
| 0.1 | 36.5 | 30.8 | 18.2 (72.9) | 31 | 93.8 / 94.8 |
| 0.2 | 37.7 | 31.6 | 20.2 (81.0) | 21 | 89.6 / 92.7 |
| 0.4 | 38.4 (bias_lab) | - | - | - | 87.0 / 94.3 |

Free-running text changes wording within the first 4-20 tokens at every bonus (expected for any perturbed greedy decode) but stays coherent, finds the planted passphrase (violet-harbor-1812) and identifies the last chapter correctly, also at 262K.

### Long context, 1 prose prompt, bonus 0.1 / exact (0)
| prompt | sessions | TTFT | tok/s per session (0.1 / 0) | total (0.1 / 0) | misses/step |
|---|---|---|---|---|---|
| 32K | 1 | 66 s | 34.95 / 32.26 | 35.0 / 32.3 | 33 / 55 |
| 32K | 2 | 65 s each | 31.14 / 28.33 | 62.3 / 56.7 | 30 / 54 |
| 128K | 1 | 280 s | 33.71 / 30.49 | 33.7 / 30.5 | 30 / 60 |
| 128K | 2 | 280 s each | 28.33 / 25.56 | 56.7 / 51.1 | 31 / 59 |
| 262K | 1 | 611 s | 30.26 / 27.50 | 30.3 / 27.5 | 31 / 60 |
| 262K | 2 | 611 s each | 23.83 / 21.71 | 47.7 / 43.4 | 30 / 60 |
Two 256K sessions fit with q8 K/V on demand (full KV 4.3 GB each) and both answered the needle question correctly. Prefill is 430-500 tok/s.

### Targets vs now (Mia, 8K, bonus 0.1 / exact)
1 session 40-50: 36.5 / 31.3. 2 sessions >= 20 each: 30.8 / 21.4 (met; also at 2 x 256K: 23.8 / 21.7). 4 sessions 90 total: 72.9 / 46.4.
Remaining levers: FP8 attention weights (-3.5 ms), fewer launches per layer (1150-1230 kernel launches per token, layer graphs only partly used), a larger bonus (0.2: 81 total at C4, 90-93% agreement), more fixed experts from the 3 GB BF16-block saving.
Drafter (shipped DSpark) on Mia is a minus: 8-row verify costs 4-5 plain steps because the expert union of 8 tokens is ~4.5/8 of 8 tokens' experts; sidecar spec 18.2 vs plain 25.3 tok/s on prose.


## 2026-12-09 (later): FP8 attention, decode switches, what the GPU is doing, docs/arXiv notes
### FP8 attention weights (lossy, MEMRA_INKLING_FP8_ATTN=1; wq, gate, wo = 8.2 GB of the 14 GB dense)
Implemented: e4m3 bytes + f32 scale per (row, 128 columns), quantized on the GPU at load; decode GEMV = warp per output row (rows 1-8, batched with the other projections); prefill dequantizes one matrix at a time into a BF16 scratch and uses the BF16 GEMM. Quality (Mia, 8K prose/code, 192 teacher-forced tokens, bonus 0): top-1 agreement with the BF16 exact stream 98.4 / 97.9 % (BF16 itself 99.0 / 99.0 against 1-row decode). Speed: no change (C1 31.4 vs 31.3, C2 20.8 vs 21.4, C4 11.5 vs 11.6 tok/s, also at bonus 0.1 / 0.2: 36.2 / 37.5 vs 36.5 / 37.7). It frees ~4 GB of VRAM, nothing else. Not worth enabling by itself.

### What bounds a decode step
nvidia-smi during decode: utilization.gpu 100 %, utilization.memory ~9 %, ~230 W (of 600 W), SM clock 2.4 GHz: a long chain of small dependent kernels (about 1150 launches per token, ~27 us each on average), not memory bandwidth, not PCIe (pinned H2D measured 42-57 GB/s), not host copies. That is why BF16 packing (-1.3 ms of kernel time) and FP8 attention (-2 to -3 ms) do not move the wall clock, while removing expert misses (routing bonus) does: the misses stall the chain.

### Decode switches (earlier-session findings, now re-measured with the routing bonus on Mia, 8K)
MEMRA_INKLING_EXL3_DECODE_GATE_UP=1, MEMRA_INKLING_ROUTER_TOPK=1, MEMRA_INKLING_LEND_ALL_SESSIONS=1, BF16 blocks on:
| bonus | C1 | C2 each | C4 each (total) |
|---|---|---|---|
| 0 | 31.97 | 21.27 | 11.74 (47.0) |
| 0.1 | 38.10 | 30.60 | 18.17 (72.7) |
| 0.2 | 40.33 | 31.57 | 20.51 (82.0) |
(Without the three switches: 36.5 / 30.8 / 18.2 and 37.7 / 31.6 / 20.2.)

### Docs and papers read for this
- NVIDIA CUDA graphs (programming guide, 12.4+/13.x): graph launch ~2.5 us + ~1 ns/node vs several us per kernel; conditional nodes (12.4, SWITCH in 12.8) let a graph branch on device values without a host round trip. The engine already graphs the pre/post-attention blocks per layer (can_layer_graph); the MoE half of each layer still needs the host (router ids -> miss detection -> copies), which is why it is not graphed. A conditional-node MoE layer would be the next structural step.
- NVIDIA cuda.core / driver 12.8+ has a batched async memcpy (cuMemcpyBatchAsync): per-expert copies (9.4 MB, ~55 per token) could be issued as one batch; copies are not the bound now.
- Linux THP doc: a pinned (GUP) huge page cannot be split; pinned memory behaves the same with or without THP, so there is nothing to gain from hugepage tuning for the pinned expert pool.
- arXiv: CCAMoE 2611.28550 (cache-conditioned routing + cache-only drafting; our residency bonus is its routing bias without the entropy term), SpecFit 2610.15417 (verify cost = expert union: confirms 8-row verify is expensive here), MoE-SpeQ 2511.14102, SP-MoE 2510.10302, SpecMoEOff 2508.21706, DraftExpert 2607.24434.


## 2026-12-09 (final recipe): Mia + BF16 blocks + DECODE_GATE_UP + ROUTER_TOPK + LEND_ALL_SESSIONS + residency bonus
Env: MEMRA_INKLING_EXL3_BF16_BLOCKS=1 MEMRA_INKLING_EXL3_DECODE_GATE_UP=1 MEMRA_INKLING_ROUTER_TOPK=1 MEMRA_INKLING_LEND_ALL_SESSIONS=1, policy_d32w, PIN 113; request field residency_bonus.

### 8K speed (tok/s; C1 / C2 each (total) / C4 each (total))
| bonus | C1 | C2 each (total) | C4 each (total) | misses C1 / C4 |
|---|---|---|---|---|
| 0 | 31.97 | 21.27 (42.5) | 11.74 (47.0) | 68 / 297 |
| 0.1 | 38.10 | 30.60 (61.2) | 18.17 (72.7) | 36 / 120 |
| 0.2 | 40.33 | 31.57 (63.2) | 20.51 (82.0) | 21 / 70 |
| 0.3 | 40.75 | 33.02 (66.0) | 21.80 (87.2) | 17 / 41 |
| 0.4 | 43.22 | 33.44 (66.9) | 22.23 (88.9) | 7.5 / 28 |

### Coherence on five real tasks, up to 900 generated tokens each, bonus 0 / 0.1 / 0.2 / 0.3
English (Raft vs Paxos), French (customer e-mail), Russian (TCP vs UDP), Hebrew (shares vs bonds), Python (merge_intervals, executed against 5 tests). All answers fluent and correct in each language at every bonus up to 0.3 (read in full); the code passes its tests at all four bonuses; trigram repetition 0.00-0.18 (French 0.1: 0.31, the model drafting the e-mail twice inside its reasoning). Single-session tok/s on these short prompts: 29-35 (bonus 0), 38-42 (0.1), 42-44 (0.2), 44-45 (0.3). English at 0 / 0.1 / 0.3 and 900 tokens did not reach the final answer because the model's reasoning ran longer (not a failure; 0.2 finished at 768 tokens).
Top-1 agreement with exact greedy (teacher-forced, 8K prose / code): 0.1: 94-95 %, 0.2: 90-93 %, 0.4: 87-94 %.
Caveat: bonus > 0 is lossy routing. 0.3 was read for coherence on five tasks only; 0.4 was measured for agreement and speed, not read.


### Long context with the final recipe (bonus 0.3 / 0.1 / exact), 8-bit KV, prose prompt, tok/s per session (total)
| prompt | sessions | TTFT | 0.3 | 0.1 | exact |
|---|---|---|---|---|---|
| 32K | 1 | 66 s | 40.21 | 38.09 | 34.28 |
| 32K | 2 | 65 s each | 32.99 (66.0) | 31.43 (62.9) | 28.82 (57.6) |
| 128K | 1 | 280 s | 38.21 | 35.92 | 31.18 |
| 128K | 2 | 280 s each | 29.81 (59.6) | 28.46 (56.9) | 25.41 (50.8) |
| 262K | 1 | 616 s | 34.05 | 32.30 | 28.75 |
| 262K | 2 | 612 s each | 24.88 (49.8) | 23.91 (47.8) | 21.91 (43.8) |
Both 256K sessions still find the passphrase and the last chapter at every bonus. Prefill 425-495 tok/s (unchanged: TTFT is the next goal).

### Status against the targets (Mia, 8K)
1 session 40-50: 40.3 (bonus 0.2), 40.8 (0.3), 43.2 (0.4); exact 32.0. 2 sessions >= 20 each: met at every size, exact included (21.3 at 8K, 21.9 at 2 x 256K). 4 sessions 90 total: 87.2 (0.3), 88.9 (0.4); exact 47.0.
Open: 4 sessions at 90 needs ~2 % more; single session at 128K/256K reaches 38.2/34.1 with 0.3; exact decode stays at 28-34 because the chain of dependent kernels (not bandwidth) sets the pace; the next structural step is a graph-conditional-node MoE layer (no host round trip per layer).


## 2026-12-09 (close): last measurements and the landed setup
- Wide coherence (coherence_lab2.py; 10 tasks: en, fr, ru, he, de, es answers, Python run against tests, arithmetic, JSON extraction, summary; up to 2,000 tokens; final recipe): 10/10 at bonus 0, 0.2 and 0.3; 9/10 at 0.4, where the English answer ran out of budget while word-counting its own draft (not a degenerate loop). Single-session tok/s on these prompts: 28-36 (0), 41-45 (0.2), 43-46 (0.3), 44-46 (0.4).
- FP8 attention at four sessions, compute-bound regime: 83.8 (0.3) and 85.8 (0.4) tok/s total vs 87.2 / 88.9 in BF16: no gain at any batch. Not landed.
- Prefill wave size: MEMRA_INKLING_SHARED_SLAB_MULT=8 (and a 1 GiB wave cap) cut waves per 8K chunk from 2171 to 286 but tile time only 15.3-16.2 s vs 15.8-16.8 s (-3.5 %); prefill is bound by its ~37,000 launches per chunk, not by per-wave overhead. Not landed. During prefill PCIe reads run at 7-11 GB/s and SM utilization at 24-35 %.
- Prefill chunk 16,368 tokens: one chunk took 1105 s (929,717 expert misses, 8.7 TB uploaded): wave and bank capacity are sized for the 8,184 design. Not usable.
- Landed on research/inkling2-small-rtx-perf: request field residency_bonus (cache-aware routing, default 0 = exact), span_rows (teacher-forced multi-row decode, the quality tool), slot_fill readout, MEMRA_INKLING_EXL3_DECODE_GATE_UP on by default, pre-gate prefetch door removed, and the box-only wave_transfer.rs / expert_waves.rs that the pushed exl3.rs already referenced. Chosen serving setup: research/inkling2-small-rtx-256k/mia-recipe.env with residency_bonus 0.3.
- Not landed (measured, dropped): FP8 attention, cache-only self draft and its hint warmer, span_verify and verify taps, dump_draft_features, the wider slab. The drafter training code in this directory stays as the record.
