# Qwen4-35B-A3B on one RTX 4090: toward 280 tok/s decode

Lane opened 2026-12-18 on `integrate/qwen4-exl3-1216` (`0631c9f`). Avi's goal: the best Qwen4 on a 24 GB card: full context (the config gives 1,048,576 positions), more than one session if possible, KV 8-bit, the n-gram table out of VRAM, Tether as the speculator (retrained on the final quant if that helps), and decode above 280 tok/s. Requantizing is allowed when it shows no large degradation. No deadline.

All numbers below: instabox RTX 4090 (24 GB, i9-11900K, 19 GB RAM), driver 620.70.06, CUDA 13.2, the published [EXL3 24 GB](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB/tree/0f66aed15f29b6cba390ec5a219482f2245baba8) build, `MEMRA_Q4E_EXL3_TRUNK=bf16`, seams `kvq,idxq=q8,trunkw8=0`, chunk 128. Decode rates come from `qwen4exp_ids` on eight chat prompts (code, an agent plan, prose, a JS refactor, a summary, Russian, Hebrew, math), reasoning off, greedy, 256 tokens each; decode excludes the first token.

## Where it stands

| Program | Decode tok/s | Tokens per round | Draft ms per round | Verify ms per round |
| --- | ---: | ---: | ---: | ---: |
| Plain, graph off | 99.0 | 1 | | |
| Plain, graph on | 105.5 | 1 | | |
| Tether depth 2 | 133.3 | 2.29 | 3.69 | 13.65 |
| Tether depth 3 | 128.9 | 2.54 | 3.89 | 16.32 |
| Tether depth 4 | 122.4 | 2.70 | 4.06 | 18.85 |
| Tether depth 6 | 109.6 | 2.87 | 4.40 | 23.28 |
| Plain, `w8s` | 112.9 | 1 | | |
| Plain, `w8s` + graph | 120.9 | 1 | | |
| Tether depth 2, `w8s` | 136.1 | 2.23 | 3.76 | 12.78 |
| Tether depth 3, `w8s` | 129.9 | 2.49 | 3.89 | 15.74 |

Over HTTP (`memra-server`, plain, 1K-token prompts): 100 tok/s. Long context, plain, device-resident: 94 tok/s at 7K, 91 at 127K, 86 at 173K; prefill about 1,200 tok/s; out of memory in prefill near 218K tokens.

## Anatomy

Plain decode with `w8s`, kernel time per token (nsys, 2 x 1,024 tokens): 6.79 ms in 1,331 launches; wall 8.86 ms. Dense int8 2.0 ms (1.48 GiB at about 740 GB/s), hyper-connection stages 1.38 ms, EXL3 head 0.46 ms, routed experts 0.90 ms, router top-k 0.23 ms.

Tether depth 3 with `w8s`, per round: 13.06 ms of kernels in 1,943 launches plus about 250 copies; wall about 19.8 ms. The CPU spends the round spinning in the driver waiting on the GPU, so the missing time is per-kernel boundary cost on the GPU, not host launch rate. Fewer kernels per round is the lever.

Largest kernel items per round: dense int8 3.3 ms (311 launches: q, k, v, the four GDN inputs and the shared gate/up run as separate launches at t > 1), EXL3 expert banks 2.4 ms, hyper-connection stages 1.6 ms, the head read twice 1.26 ms (verify at 4 rows, then Tether's draft over the full 248,320-row head), Tether's bf16 projections 1.0 ms, the GDN scan 0.63 ms, per-row f32 cuBLAS calls 0.36 ms.

## Experiments

1. **Packed EXL3 dense (`x3dense`), negative.** Running the checkpoint's own K8 trellises through `memra_exl3_apply_rows` instead of the bf16 twin: plain 100.6 -> 93.8 tok/s with the same text. The GDN projections could not be served this way: their rows are reordered after load (a twin check refused all 90 at relative error above 1). Each packed call is three launches, which costs more than the bytes it saves on these shapes.
2. **`w8s`: weight-only int8 dense twin.** int8 with one f32 absmax scale per 32 weights, f32 activations, one kernel for 1 to 12 rows whose per-token chain does not depend on the row count (verify rows equal the t == 1 row). 160 slabs, 1.48 GiB; worst relative difference to the bf16 twin 2.1%. Plain +14% (99.0 -> 112.9). Tether acceptance drops slightly (2.29 -> 2.23 tokens per round at depth 2): Tether was trained on bf16 states. The fidelity panel has not been run on it yet.
3. **`pinh2d`: step-pool uploads staged through a page-locked ring, neutral.** Token-identical output, same speed: the pageable uploads were not on the critical path.
4. **One w8s launch per projection group at every t (`stacked_rows_w8` arm).** Tether depth 2: 136.1 -> 141.8 tok/s (verify 12.78 -> 12.17 ms per round); depth 3: 129.9 -> 134.4; depth 4: 124.4. All eight continuations identical to the per-part launches.
5. **What w8s costs in fidelity.** `qwen4exp_ids` now has a teacher-forced `score` mode: the prefix through chunked prefill, then every later position in forwards of at most 12 rows, so the decode and verify programs produce the logits. On the eight prompts plus 128 tokens of the bf16 trunk's own continuation each (1,024 positions), w8s against the bf16 twin: KL mean 0.0081, p99 0.160, max 0.454, top-1 97.4%. That is the expected price of absmax int8 on groups of 32 (step near 0.02 sigma, about five times bf16's per-weight error; bf16 itself costs about 0.0004 against the F32 reconstruction). An MSE clip search over eight scales changed no group: at 8 bits clipping never pays. The published build sits at about 0.031 against BF16, so w8s alone would add roughly a quarter; it only makes sense inside a quant plan that spends the freed memory (about 1.2 GB once the bf16 twins go) on expert bits, where the 4.43-bpw candidate bought -0.013.

## Next

Current best (Tether depth 2, w8s + grouped launches + the four Ada probes): 153.1 tok/s, 2.23 tokens per round, about 15 ms per round of which about 10 ms is kernels. Profile of that round with graph nodes traced: dense int8 2.24 ms, hyper-connection stages 1.6 ms, experts 1.56 ms, head 1.04 ms (verify 0.57, Tether's full-vocabulary draft head 0.47), Tether bf16 projections 0.96 ms, GDN scan 0.49 ms, per-row f32 cuBLAS 0.43 ms.

Two tracks:

**A. Acceptance: retrain Tether on the quantized target.** Tether's training validation reached about 4.18 expected tokens per cycle against the FP8 target; against the EXL3 24 GB build on the 4090 it delivers 2.23 at depth 2 and 2.65 at depth 4. The trainer (`tether-qwen4/scripts/train_qwen4_tether_vllm.py`) runs the target live in vLLM. Plan: decode the EXL3 build to full weights (the quantized values), store them as FP8 with `myron quant export`, train against that target (warm start from v4 mega-final) on an instabox PRO 6000, then measure acceptance here. Retrain again after the final requant with the same script.

**B. Round cost.** In order of expected milliseconds: hyper-connection weights to int8 with a faster kernel (about 0.8); a trimmed draft head for Tether (about 0.4); index_qk_proj on a twin instead of per-row f32 cuBLAS (about 0.3); w8s at 3 rows from 660 to about 850 GB/s (about 0.5); expert banks. Then the quant plan (dense below 8 bits only if the KL budget allows, the freed memory to expert bits and context), and host-resident KV for 1M context and a second session.

## Correctness gate used for every change

Greedy Tether output must equal plain greedy output token for token on all eight prompts (it does on the baseline, with w8s, with the grouped launches and with hcw), and a seam that claims to be data movement only must reproduce the previous tokens exactly.

## More experiments

6. **`hcw` (warp-row hyper-gate stage 1) with the warp-batch kernel for verify rows.** Bit-identical between decode and verify (Tether output equals plain on 8/8), but no faster: plain 113.0 (from 112.9), Tether depth 2 138.0 (from 141.8). Left off. Found on the way: the warp-batch stage-1 kernel needs the dynamic shared-memory opt-in above 48 KB (t >= 7 rows), which the batched path never set; fixed.
7. **The Ada probes combined.** The December 16 verify fusions and graphs (`conv`, `glu`, `draft_graph`, `verify_graph`, each a per-request field) were measured one at a time on their own builds. Combined here on top of w8s and the grouped launches; the verify-graph census assumed a rewind copy in every segment, which the fused convolution removes, so it now accepts kernel-only segments when `conv` is armed. Tether, all four armed, eight chat prompts, Tether output identical to plain on 8/8 at every depth:

| Program | Decode tok/s | Tokens per round | Draft ms | Verify ms |
| --- | ---: | ---: | ---: | ---: |
| depth 2, w8s + grouped (base) | 141.1 | 2.23 | 3.78 | 12.18 |
| + verify graph only | 146.7 | 2.23 | 3.75 | 11.59 |
| + glu only | 146.2 | 2.23 | 3.73 | 11.67 |
| + draft graph only | 143.5 | 2.23 | 3.55 | 12.14 |
| + conv only | 142.9 | 2.23 | 3.72 | 12.04 |
| depth 2, all four | 153.1 | 2.23 | 3.63 | 11.08 |
| depth 3, all four | 145.8 | 2.49 | 3.72 | 13.79 |
| depth 4, all four | 132.8 | 2.65 | 3.90 | 16.68 |

Since the lane began: Tether depth 2 133.3 -> 153.1 (+15%).
8. **`w8tether`: Tether's own projections from an int8 copy.** Depth 2, all four probes armed: draft 3.63 -> 3.35 ms per round, acceptance unchanged (1,114 of 1,814), decode 153.1 -> 153.8 (noise level); depth 3 145.8 -> 144.3. Output identical to plain at every depth. Left off.

9. **Tether retrained on the quantized target, flat.** The EXL3 24 GB build decoded into the FP8-release layout (64,361 keys, decode checked against the ExLlamaV3 forward at relative error 5e-4), Tether v4 warm-started and trained 2,400 steps against it on a PRO 6000. Validation expected tokens per cycle: 4.029 at step 0, 4.018 at 400, 4.030 best (step 2,000). On the 4090 at depth 2: 156.1 tok/s and 2.22 tokens per round against 154.2 and 2.23 for the published Tether, inside noise; depth 3 144.9 against 149.2. The quantization mismatch is not what limits acceptance. The loader accepts the retrained digest beside the published one.
10. **Where a round's idle time went: the n-gram table on disk.** Timeline of one depth-2 round: 2.36 ms with the GPU idle between the verify readback and the next draft's uploads. Timers inside Tether's propose: the 16 n-gram row gathers took 1.46 ms on average (p50 1.77 ms). The box has 20 GB of RAM, so the 20.8 GB K8 ring table cannot stay in the page cache (0.4 GB of it was resident), and its disk is a virtual block device with 4 KB random reads at p50 433 µs, p90 3.1 ms, max 62 ms; 16 parallel reads take 2.3 ms. During decode the process took about 850 major faults per second, about 12 per round. Every number before this item carries that cost, including the 153.1 above. A host whose RAM holds the table never sees it.
11. **Prefetch for Tether's rows.** Tether's 16 rows were gathered one after another; the target's own gather already issues `MADV_WILLNEED` for all its rows first. Same call added to Tether: draft 3.57 -> 3.28 ms per round, output identical.
12. **The n-gram table in host RAM as NVFP4.** `tools/ng2nvfp4.py` converts the release FP8 table (one global scale) to NVFP4 (E2M1 codes, an E4M3 scale per 16, one F32 scale), 11.5 GB, which `MEMRA_Q4E_NGRAM_NVFP4` loads into RAM in place of the mapped rings (`MEMRA_Q4E_NGRAM_NVFP4_OVER_EXL3=1` lifts the EXL3 guard for this probe). Tether's gather: 1.46 ms -> 11 µs. Eight chat prompts, Tether output identical to plain on 8/8:

| Program | Decode tok/s | Tokens per round | Draft ms | Verify ms |
| --- | ---: | ---: | ---: | ---: |
| plain, K8 rings from disk | 121.8 | 1 | | |
| plain, NVFP4 in RAM | 131.7 | 1 | | |
| depth 2, K8 rings from disk | 154.2 | 2.23 | 3.56 | 11.03 |
| depth 2, NVFP4 in RAM | 217.2 | 2.24 | 1.87 | 8.44 |
| depth 3, K8 rings from disk | 149.2 | 2.49 | 3.58 | 13.50 |
| depth 3, NVFP4 in RAM | 208.2 | 2.52 | 2.29 | 9.89 |

The verify gains as much as the draft: its own gather of the round's rows faulted too. The price is fidelity: against the K8 rings, teacher-forced over the same 1,024 positions, KL mean 0.014, p99 0.27, max 0.83, top-1 97.5%. On a host with 32 GB or more the K8 table stays cached and the speed comes without that cost; on a 20 GB host the 4-bit table is the way to keep it off the disk.
13. **A block-trimmed draft head does not pay.** The EXL3 head trims only in aligned 128-token blocks. Ranked by frequency over 29.3 M tokens of Tether's own harvest (English, Russian, Hebrew, Spanish, French, Chinese, code), 95% token coverage needs 534 blocks (27.5% of the vocabulary), 99% needs 1,060 (54.6%). At most about 0.3 ms per round for a few percent of acceptance: dropped.
14. **`w8tether` again, without the disk noise.** With the table in RAM the int8 copy of Tether's projections pays: depth 2 217.6 -> 224.0 tok/s (draft 1.86 -> 1.54 ms), depth 3 214.5 -> 219.0, depth 4 195.7 -> 198.5; acceptance unchanged, output identical to plain at every depth.
15. **`projb16`: the indexer and PLE projections on exact bf16 twins.** The QSA indexer projection (10 layers) and the PLE value and key projections ran as per-row f32 cuBLAS calls in verify (45 launches, 0.42 ms per round). Their values are bf16 in the checkpoint, so a bf16 twin is exact; rows up to 12 now go through the trunk kernels (one weight read for all rows), prefill keeps cuBLAS. Depth 2 224.0 -> 229.3, depth 3 219.0 -> 224.8, plain 131.7 -> 133.4. Tether output identical to plain on 8/8; plain itself changes late in 3 of 8 continuations (tokens 73, 77 and 137), the accumulation order of a different kernel over the same weights.

## Next (after item 15)

Best: Tether depth 2 at 229.3 tok/s (seams `kvq,idxq=q8,trunkw8=0,graph=0,w8s,w8tether,projb16`, the four Ada probes, the n-gram table in RAM). A round is 1.53 ms of draft and 8.21 ms of verify; 280 at 2.24 tokens per round needs 8.0 ms. Kernel time per round from the profile with the table in RAM: experts 1.83 ms, dense int8 2.22, hyper-connection stages 1.63 (they read 656 MB of bf16 low-rank weights per round at 510 to 570 GB/s), heads 1.04 (verify 0.57, Tether's draft 0.47), GDN 0.64. Idle is down to 0.5 ms per round. In order: stage 3 of the hyper-connection gate issues its loads one warp step at a time (prefetch, bit-identical); a token-level trimmed draft head; hyper-connection weights in int8; experts and w8s at three rows.

16. **Prefetching the hyper-connection weight loads, negative.** Stage 1 at t == 1 loading its four rows before the RMS pass, and stages 2+3 and 3 (multi-row) issuing each warp's four up-weight loads together: output bit-identical to the previous build (8/8), but plain 133.4 -> 131.4 and depth 2 229.3 -> 226.5. Reverted.
17. **`w8smma`: the int8 dense slabs on tensor cores.** Each verify row added about 0.48 ms of w8s time: the warp-per-row kernel re-reads every token row of x for every output row, so it falls from about 940 GB/s at one row to 500 at five. `qmatvec_w8s_mma4_f32` puts 8 output rows on one warp (m16n8k16, f16 activations, int8 weights exact in f16, f32 accumulate, scale per 32-group, K split four ways); microbenchmark on the 12,352 x 2,048 slab: 930 GB/s at one and three rows against 978 and 821. A row's result does not depend on how many rows ride with it, so verify still equals decode. In the engine, slabs of 8,192 rows or more take it (smaller ones lose: launch-bound and, for Tether's slabs, f16 activations cost acceptance):

| Program (table in RAM, w8tether, projb16) | Decode tok/s | Tokens per round | Draft ms | Verify ms |
| --- | ---: | ---: | ---: | ---: |
| plain | 133.4 -> 131.0 | 1 | | |
| depth 2 | 229.3 -> 229.7 | 2.24 -> 2.25 | 1.53 -> 1.54 | 8.21 -> 8.26 |
| depth 3 | 224.8 -> 229.3 | 2.52 -> 2.53 | 1.73 | 9.55 -> 9.35 |
| depth 4 | 198.5 -> 214.7 | 2.67 -> 2.71 | 1.97 | 11.67 -> 10.80 |

Tether output identical to plain on 8/8 at every depth; against the previous plain build, teacher-forced KL 0.0031 (p99 0.071, top-1 98.7%) for the f16 rounding. Small at depth 2, real at depth 3 and 4. Kept behind the seam.
18. **`hc8`: hyper-connection weights in int8, negative.** Every hc-diet kernel (decode stage 1 and 2+3, verify stage 1 and 3) reading int8 copies (absmax per 32, 0.36 GiB for the 242 gate slabs) instead of the bf16 twins: plain 131.0 -> 135.2 but depth 2 229.7 -> 229.0 (verify only 8.26 -> 8.16 ms; these kernels are latency-bound, not byte-bound), and teacher-forced KL 0.0106 (p99 0.20, top-1 97.3%) against the bf16 gates. Dropped.
19. **A token-level trimmed draft head for Tether.** `tools/tokfreq.py` ranks tokens by frequency over 29.3 M tokens of Tether's harvest; the top 65,536 (`tether-trim-64k.txt`) cover 98.7%. `Tether::arm_trim` decodes those rows once from the EXL3 head (the head applied to basis vectors), rounds them to bf16 and stores a w8s int8 slab (144 MiB); Tether's top-16 runs over it and maps back to token ids (ascending, so ties order as before). `MEMRA_Q4E_TETHER_TRIM` arms it in `qwen4exp_ids`.

| Program (table in RAM, w8tether, projb16, w8smma) | Decode tok/s | Tokens per round | Draft ms | Verify ms |
| --- | ---: | ---: | ---: | ---: |
| depth 2, full head | 230.3 | 2.25 | 1.53 | 8.24 |
| depth 2, 64K trim | 236.6 | 2.24 | 1.21 | 8.24 |
| depth 2, 96K trim | 235.4 | 2.25 | 1.30 | 8.25 |
| depth 3, full head | 229.5 | 2.53 | 1.72 | 9.35 |
| depth 3, 64K trim | 237.5 | 2.52 | 1.30 | 9.32 |
| depth 3, 96K trim | 236.7 | 2.53 | 1.38 | 9.34 |

Output identical to plain on 8/8 in every row. Best so far: depth 3 with the 64K trim, 237.5 tok/s.
20. **Admitting only Tether's confident prefix.** A verify row costs about 1 ms, so a deeper draft pays only where Tether is likely right. The probe's per-request `cutoff` keeps the draft prefix whose selector confidence stays at or above the cutoff; `fixed_cost` picks the length that maximizes expected tokens per (fixed cost + rows). With the 64K trim and the seams of item 19, output identical to plain on 8/8 in every case:

| Draft depth, admission | Decode tok/s | Tokens per round | Draft ms | Verify ms |
| --- | ---: | ---: | ---: | ---: |
| 3, all (item 19) | 237.5 | 2.52 | 1.30 | 9.32 |
| 3, cutoff 0.3 | 249.2 | 2.46 | 1.28 | 8.59 |
| 4, cutoff 0.3 | 249.0 | 2.61 | 1.41 | 9.06 |
| 4, cutoff 0.4 | 248.9 | 2.53 | 1.40 | 8.80 |
| 4, cutoff 0.5 | 247.3 | 2.46 | 1.40 | 8.59 |
| 4, fixed cost 6 | 247.1 | 2.63 | 1.43 | 9.23 |
| 5, cutoff 0.3 | 251.6 | 2.70 | 1.55 | 9.24 |
| 5, cutoff 0.4 | 251.3 | 2.62 | 1.54 | 8.95 |
| 5, fixed cost 5 | 249.7 | 2.69 | 1.55 | 9.28 |
| 6, cutoff 0.5 | 247.1 | 2.57 | 1.68 | 8.80 |

Best: depth 5 with cutoff 0.3, 251.6 tok/s.
21. **`hc23mt`: stages 2 and 3 of the verify read gate in one launch.** Bit-identical (output unchanged); depth 5 cutoff 0.3: 251.3 -> 251.9. Launch count is not where the hyper-connection time goes.
22. **`w8smmatether`: Tether's own int8 slabs on tensor cores.** Tether's 2,048- and 4,096-row projections ran at 350 to 380 GB/s with five draft rows on the warp-per-row kernel. On `qmatvec_w8s_mma4_f32` (f16 activations, draft only): draft 1.56 -> 1.42 ms per round, acceptance unchanged (1,283 of 1,976 both ways), depth 5 cutoff 0.3 251.9 -> 255.0 tok/s, output identical to plain on 8/8. `graph=1` lifts plain decode 131.3 -> 141.0 and leaves the spec path unchanged, so the probes now run with it.

Best so far: 255.0 tok/s (seams `kvq,idxq=q8,trunkw8=0,graph=1,w8s,w8tether,projb16,w8smma,hc23mt,w8smmatether`, the n-gram table in RAM, the 64K Tether trim, draft depth 5 admitted at confidence 0.3).
23. **`shexpar`: the shared expert on a side stream.** The routed experts' EXL3 kernels and the shared expert (int8 gate/up, SiLU, int8 down, input gate: five small launches per layer, about 0.75 ms per round) are independent within a MoE layer. Under the seam, decode and verify rows fork the shared expert onto a second stream (the runtime's stream override, an event at fork and one at join, both legal inside graph capture) and the main stream only does the final add after the join. Same kernels, identical values: output equal to the run without it on 8/8, plain and Tether. Depth 5 cutoff 0.3: 254.9 -> 264.1 tok/s (verify 9.22 -> 8.85 ms per round); plain unchanged at 141.

Best so far: 264.1 tok/s.

24. **Smaller probes, all negative.** `hc0fold` (stage 0 of the verify read gate folded into stage 1, every block recomputing its stream's RMS scales bit-identically): 262.0 -> 251.6. `MEMRA_HC_MT_RPB` 1, 4, 8, 16 against the shipped 2: 252.2, 260.4, 256.9, 254.2 against 262.6. `tstack` (Tether's [qkv; adjacent] and [gate; up] as one launch each): 264.4 -> 263.9. A byte-permute int8-to-f16 conversion in the tensor-core w8s kernel: bit-identical, 3 to 15% slower in the microbenchmark. Verify without the verify graph: 262.6 -> 256.8, so the eager QSA and PLE layers that stay outside it are worth at most about 0.1 ms per round. The tensor-core w8s kernel reaches about 900 GB/s alone and 620 to 680 GB/s inside the engine.
25. **`gdnw`: the GDN step scan with one warp per state row.** The block-per-row scan synchronizes its 128 threads about seven times per token. One warp per row (four elements per lane, four rows per block) turns every reduction into warp shuffles. Decode and verify share the new core, so Tether output still equals plain on 8/8; against the block scan, the reduction order moves plain decode (one position at a time, teacher-forced over 1,024 positions: KL mean 0.0025, p99 0.046, top-1 99.1%, about the noise of any reassociation in this model, where near-tied routes flip). Verify 8.84 -> 8.41 ms per round, plain 141.1 -> 142.6. Depth 5 cutoff 0.3: 264.2 -> 267.2 tok/s; tokens per round 2.70 -> 2.60 on the changed continuations, so at equal acceptance the round time would give about 275.

26. **A 24-prompt set.** Changing continuations moved acceptance by 4% on eight prompts, more than the effects being measured. `chat24` adds 16 prompts (Rust, SQL, an on-call runbook, bash, a mutex explainer, an email, a science explainer for children, React, a migration plan, French, German, Spanish, Hebrew, Russian, YAML, a profit calculation). Depth 5 cutoff 0.3 on 24 prompts: 255.6 tok/s without `gdnw`, 261.7 with it (2.55 and 2.52 tokens per round); plain 141.1 and 142.7. Spec equal to plain on 24/24 both ways.
27. **`tether4`: Tether in int4.** Rounding Tether's weights to int4 levels (absmax / 7 per 32) first, as a simulation on the int8 kernels: acceptance 2.52 -> 2.49 tokens per round on 24 prompts. `qmatvec_w4s_mma4_f32` then reads the int4 codes directly (the trimmed head drops from 144 to 80 MiB): draft 1.41 -> 1.21 ms per round, 261.7 -> 265.0 tok/s, output identical to plain on 24/24. The `MEMRA_Q4E_TETHER_Q4SIM` probe stays in `qwen4exp_ids` for the next acceptance check.

28. **Tether against the target's own MTP on this build.** Same seams (with `gdnw`), 24 prompts, output identical to plain on 24/24 for all: MTP with 2 proposals 229.3 tok/s (2.34 tokens per round, draft 1.64 ms), MTP with 3 proposals 223.1 (2.70, draft 2.43 ms), Tether depth 5 cutoff 0.3 with `tether4` and the trim 265.0 (2.49, draft 1.21 ms). Tether now wins by 16%, through cheaper drafting and admission, not acceptance: at a fixed depth of three, MTP's 2.70 tokens per round beat Tether's 2.52. That gap is the drafter target.

29. **`idxr16`: a rounded bf16 copy of the QSA indexer projection.** `projb16` built exact twins for the PLE projections but none for the indexer (0 of 10: the EXL3 build's indexer values are not bf16-exact), so verify still ran two f32 cuBLAS GEMVs (7.4 + 4.5 µs) per QSA layer. The indexer's output only fills its raw-key cache and scores blocks once a row passes the selection budget (2,048 blocks), so below that the rounding cannot change attention: plain output with and without the seam identical on 24/24, Tether equal to plain on 24/24. Depth 5 cutoff 0.3: 265.4 -> 268.7 tok/s (verify 8.29 -> 8.17 ms), plain 142.7 -> 143.1. Past the budget the selection can differ; not yet measured at long context.

30. **Split-K attention chunk 32 -> 16 entries.** At chat lengths the fd kernel ran only a few splits per (kv head, row), about 80 blocks on a 128-SM card. Sixteen entries per split doubles the blocks (the combine table grows to 256 splits, so long rows still fit). A reassociation of the attention sums, the same in decode and verify: Tether equal to plain on 24/24, plain continuations moved on 18 of 24. Plain 143.1 -> 144.6 tok/s, depth 5 round 9.37 -> 9.25 ms (269.4 tok/s at 2.47 tokens per round on the changed continuations, against 268.7 at 2.49).

31. **Two or four 8-row tiles per warp in the int8 tensor-core kernel, negative.** The profile put the int8 dense slabs at 2.7 ms of a 9.25 ms round, about 580 GB/s, and the kernel reads the f32 activations of six verify rows at three times the weight bytes per warp. A variant that loads and converts each activation fragment once and feeds 2 or 4 output tiles was bit-identical (plain and Tether output equal to the previous build on 24/24) but slower: plain 144.7 -> 134.3 (2 tiles) and 133.7 (4), depth 5 269.2 -> 254.1 and 253.5 (verify 8.09 -> 8.65 ms). The activation reads hit L1 and were not the limit; halving the block count cost more. Dropped.

32. **Three small probes, none kept.** (a) `MEMRA_Q4E_W8SMMA_MIN_ROWS` 8192 -> 2048 / 1024 now that Tether's slabs are on tensor cores anyway: the microbenchmark says the warp-per-row kernel reaches 430 GB/s at six rows against 945 for the mma kernel on a 2,048 x 4,096 slab, but in the engine the round moved only 9.27 -> 9.27 / 9.21 ms, plain 144.7 -> 141.4 / 139.9 (one-row decode prefers the scalar kernel), and plain output changed on 21 of 24 prompts from the f16 activations; the 275.0 tok/s at 1,024 is mostly the changed continuations (2.50 tokens per round). (b) `MEMRA_HC_MT_RPB` 1 / 2 / 3 rows per block in verify hc stage 1 (default 4 above width 4): verify 8.58 / 8.14 / 8.27 ms against 8.09, bit-identical. (d) Hidden dims per block of the fused verify hc stage 2+3 (`hc_diet_stage23_mt_f32`, launcher constant 8) at 2 / 4 / 16: verify 8.22 / 8.11 / 8.19 ms against 8.10, bit-identical; 8 stays. (c) Host graph-launch time measured in real runs: the verify graph's 11 segments take 1.3 us per launch at width 6 and Tether's draft graph 3.4 us; the 0.1-0.3 ms `cuGraphLaunch` calls in the nsys trace come from per-node graph tracing, so host launch is not a real cost. The microbenchmark's 900+ GB/s for the 12,352-row slabs is inflated by the 72 MB L2 (the bench re-reads one slab); the engine's ~680 GB/s is from DRAM.

33. **Expert-grouped EXL3 verify tiles, negative.** A diagnostic over the attention layers' routed slots (best24, depth 5) counted distinct experts per verify chunk: 12.0 of 16 slots at width 2 (75%), 15.5/24, 18.9/32, 22.4/40, 26.6 of 48 at width 6 (55%). Grouped kernels (`exl3_group_slots` builds the table on the device; gate+up and down decode each 16x16 trellis tile once per expert and run the unchanged per-slot fma chain for every member) passed `--verify-glu-gate` bit-for-bit and kept plain and Tether output identical on 24/24, but verify went 8.10 -> 8.27 ms (268.7 -> 264.0 tok/s): the slots of one expert now run serially inside one block, and the duplicate weight bytes were already served by L2, so the trellis decode was never the limit. Same verdict as the NVFP4 `moeu` probe, reached by a different route. Dropped.

34. **Tether's int4 slabs on 8 and 16 warps per tile (`MEMRA_Q4E_W4S_KS`, default 16).** The draft's w4s slabs are small (about 256 eight-row tiles each), so the 4-warp K-split kernel leaves two blocks per SM and too few loads in flight. Same program with K split 8 or 16 ways (block 256 / 512): draft 1.11 -> 1.05 -> 1.01 ms per round, depth 5 cutoff 0.3 271.0 -> 272.8 -> 274.3 tok/s in one session (same accepted count, one draft token fewer over the run; Tether equal to plain on 24/24). A bit-trick nibble decode (0x6400 | n minus 1032, same B fragments) was bit-identical but moved the draft only 1.18 -> 1.17 ms: the slabs are latency-bound, not instruction-bound. The session's 4-warp baseline (271.0, draft 1.11 ms) sits above the earlier 269.2 (1.18 ms) for no code reason; compare within a session.

35. **Long context, and `w8sdiet` to reach it.** Long prompts (memra's own Rust source and docs ending in a question about the code; chunked prefill 512) on the item-34 build: Tether depth 5 at 8K 206.1 tok/s (2.23 tokens per round), 32K 159.5 (1.92), out of memory at 64K; plain at 96K 129.0, 128K 82.7, out of memory at 192K; prefill 1,230 to 1,660 tok/s. After load 21.98 of 23.57 GB are in use, and a token of context costs about 15 KB, so the 2.7 GB left caps the context. `MEMRA_Q4E_W8S_DIET=1` drops the bf16 trunk twins once their w8s slabs exist (2.62 GiB): a placeholder keeps each slot, a new `W8Entry::W8s` serves decode and verify rows on the w8s kernels through the existing resident-slab hooks, and prefill GEMM chunks get bf16 rows rebuilt from the int8 slab (`w8s_rows_to_bf16`). On the 24 chat prompts: speed unchanged (plain 144.4 -> 144.2, verify 8.08 -> 8.09 ms), Tether equal to plain 24/24, plain continuations moved on 23 of 24 (prefill now reads the int8 weights). Long context with the diet: Tether 64K 137.7 tok/s (2.12), 128K 105.3 (2.20) with 1.17 GiB still free; plain 192K 119.3, out of memory at 256K. Teacher-forced over a 4K prefix, the diet against no diet is exact when prefill runs in 8-row chunks (KL 0, all decode and verify paths unchanged); with 512-row chunks the two differ by KL 0.24, but that is the size of a gap this build already has between its own prefill programs: 8-row against 512-row chunked prefill of the same 4K prefix differs by KL 0.38 without the diet (0.22 with it, both paths then reading the same weights), and switching off kvq (0.23), idxq=q8 (0.27), idxr16 (0.36) or gdnw (0.38) does not close it. Open: which prefill program is the more faithful one at long context.

36. **256K with Tether.** The owner's bar: 256K context with Tether at the speed target, less is not usable. Getting the 262,144-token prompt through took five memory changes, found with `MEMRA_ALLOC_TRACE` and a new `MEMRA_Q4E_MEM_REPORT` (pool and device free after the state, then every 32K prefill positions):
    - `w8sdiet` also drops Tether's bf16 matrices once their int4 slabs exist (`Matrix::apply` always takes the slab).
    - The indexer key cache and pooled mirrors grew to the next power of two (a 256K request reserved 524,288 raw-key rows); they now grow by 1/8 (`idx_grow_rows`).
    - The diet ran after the last layer loaded, leaving 8-50 MB holes inside pool chunks that still held live weights: 1.3 GiB the pool could neither trim nor give to a 143 MB KV buffer. `w8s_layer_now` builds each layer's slabs and drops its twins as the layer loads, so the next layer reuses the space: after load the pool holds 18.03 GiB reserved for 17.81 used (was 20.47) and the device has 4.49 GiB free (was 2.71); after a 256K state, 2.15 GiB (was 1.02).
    - Masked QSA prefill built a bf16 copy of the whole q8 K/V cache for every chunk and layer (0.54 GB at 256K, rewritten each time). `MEMRA_Q4E_FA_Q8=1` runs `fa_prefill_q8kv_pp_mask`: the same masked kernel with its bf16 smem stage filled by inline dequant of the cache rows (the bytes the dequant pass wrote). Bit-identical (32K plain output equal, prefill 1,529 vs 1,512 tok/s).
    - Long prefills trim the pool before each chunk past 64K positions and before a 64K+ state is allocated; the indexer scorer's slab follows `MEMRA_Q4E_IDX_SCORE_CAP_MF` (8 here).
    Result, Tether depth 5 cutoff 0.3, chunked prefill 512: **256K prompt: prefill 993 tok/s (264 s to the first token), decode 140.4 tok/s at 2.10 tokens per round, 0.54 GiB free at the end.** Short prompts unchanged (271.9 tok/s). Decode at 256K is about half the short-prompt rate; that is the next target.

37. **256K decode: the indexer, batched (`MEMRA_Q4E_IDX_ROWS=1`).** At 256K a verify round took 13.71 ms against about 8 ms on short prompts (draft unchanged, 1.10 ms). nsys over 10 s of 256K decode: `qsa_index_score_warp_f32` (85 us a call) and `qsa_index_topk_u32` (78 us, one block of 1,024 threads on one SM) together took about 30% of the time, because the verify path ran the decode selection once per row: every row re-read the 33 MB pooled-key mirror of each QSA layer and ran top-k on its own. `idx_dec_select_dev_rows` keeps the per-row prep (query norm and rope, pooled block append) in row order, then scores all t rows in one launch and runs one top-k launch with a block per row; `qsa_index_score_warp_rows_f32` puts the rows in the lanes the single-row kernel left idle (lane = row x heads + head; 4 heads used 4 of 32 lanes), so each warp stages its key row once for every row. Same per-(row, block) arithmetic and the same tie-broken selection: Tether output at 32K identical with and without. Verify per round: 32K 9.11 -> 8.59 ms; 256K 13.71 -> 11.95 (batched top-k only) -> 10.21 ms. **256K decode 140.4 -> 159.2 -> 183.2 tok/s** (2.10 tokens per round on this prompt). Both indexer kernels were latency-bound, not bandwidth-bound: four key blocks per warp in `qsa_index_score_warp_rows_f32` (four independent chains per lane, each in the original order) and four loads in flight per thread in the top-k histogram pass, both bit-identical (32K output equal to the previous build): 256K verify 10.21 -> 9.70 ms, **decode 191.9 tok/s**. A three-pass (11/11/10-bit) radix top-k with ties resolved in the ordered compaction gave the same output but no gain (256K verify 10.21 -> 10.40 ms); dropped.

38. **bf16 pooled keys for the decode/verify indexer scorer, not kept.** A bf16 copy of the pooled-key mirror (converted as blocks complete, row count clamped on every rewind; decode and verify read it through the same rows kernel, so Tether output still equalled plain at 32K) halved the score kernel's bytes but moved 256K decode only 194.0 -> 196.1 tok/s (verify 9.58 -> 9.48 ms): the scorer is now as much latency as bandwidth. It does change selections: plain decode of the 32K prompt first diverged from the f32-key run at token 115 of 256. The teacher-forced score mode cannot price it (its rows take the f32 prefill selection, KL read 0), so with about 1% to gain and no KL measurement it was dropped.

39. **Two more probes, not kept.** (a) Software prefetch of the next 16x16 trellis tile in `exl3_head_rows` (the 381 MB 6-bit EXL3 head, about 0.6 ms of every round at any context): verify unchanged at 8.07 ms per round, so the head is not load-latency bound. (b) Warp-aggregated histogram increments (`__match_any_sync`) in the indexer top-k: 256K verify 9.58 -> 9.89 ms, slower. The top-k ordered compaction by contiguous slices (two barriers instead of four per 1,024 blocks) was kept: 256K verify 9.70 -> 9.58 ms, **decode 194.0 tok/s**, output identical. Same content at 8K and 32K decodes at 209.1 and 215.1 tok/s, so 256K is within 7-10% of short context for this workload.

40. **Indexer top-k across SMs (`MEMRA_Q4E_IDX_TOPK_MC=1`).** The batched selection still ran one CTA per verify row, so a 256K step used 3-6 of 128 SMs for 60-90 us per QSA layer. `qsa_index_topk_mcta_u32` gives each row C = ceil(blocks / 4,096) CTAs (16 at 256K); each thread loads its 16 keys once into registers, every radix pass builds a CTA histogram, CTAs of the row meet at a barrier in global memory (atomic counter plus generation word) and each sums the C histograms the same way, and the final ordered compaction scans counts across the row's CTAs, taking ties at the threshold by index, so the set and order equal the one-CTA kernel. Microbench on a captured 256K verify slab (3 rows x 65,536 blocks, `tools` not kept): 88.3 -> 15.5 us, outputs identical, also with forced ties (scores rounded to 0.25). A per-warp private histogram variant of the old kernel was slower (256K decode 193.4 -> 189.8). In the engine: Tether output equal on 24/24 chat prompts, at 32K and at 256K (256 tokens); **256K verify 9.56 -> 9.18 ms, decode 194.3 -> 201.3 tok/s**; 32K 215.6 -> 216.1; chat set 271.8 -> 272.5. Runs only when the grid fits one CTA per SM.

## Drafter track (started 2026-12-18)

Tether v4 (393 M dense trunk, 127 M rank-256 trilinear selector codebooks, no draft KV cache; it reads target attention pages and GDN state) is trained by `tether-qwen4/scripts/train_qwen4_tether_vllm.py`: an in-process vLLM FP8 teacher, a top-16 shortlist with DPACE survival weights, a top-128 soft KL to the teacher, a pre-head feature L1, on-policy DAgger rollouts, and a per-domain non-regression guard on `best/`. The published v4 came from about 20 M anchors over 172 K greedy target conversations on four PRO 6000s plus a long-context stage; the 2,400-step continuation of item 9 was small next to that. Validation by domain (expected tokens per cycle): multilingual 2.99 and prose 3.08 trail agentic 4.56, software 4.95 and structured 5.55, and the 24-prompt set leans on prose and other languages.

New data: `shard_ml1218` (10,222 WildChat prompts: 6,222 multilingual over 14 languages, 4,000 English prose; every prompt already in the harvest excluded by normalized hash, every prompt sharing an 8-word shingle with the benchmark prompts excluded). vLLM on two L4s could hold only about three 4K sequences beside the FP8 weights, so the greedy continuations are generated on the 4090 by memra itself (Tether depth 5, output identical to plain), single turn: the exact serving numerics, 8,222 prompts. Training waits for a PRO 6000.

## Artifacts

The lane's model artifacts live in `Avifenesh/Qwen4-35B-A3B-4090-lane` (Hugging Face, commit 1a07a65f): the NVFP4 n-gram table, the Tether retrained on the EXL3 target, and the 64K trim list, with SHA256SUMS.
