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
