# qwen4_moe on RTX 4090 (sm_89) — port notes, 2026-12-14

Hardware: RTX 4090 24 GB, i9-11900K 12 vCPU, 24 GB RAM.
For the later EXL3 measurements, see the [paired verifier runs](../modelplan-onboarding-qwen4-exl3-20261215/ADA.md).

## Step 1: sm_89 build path (`ada_mma`)
- build.rs: target 89 sets `-DMEMRA_ADA_MMA=1` and `cfg(memra_ada_mma)`, like Hopper's `hopper_mma`: the sm_80-class tensor-core code (bf16/f16 mma.sync, ldmatrix, cp.async) that the portable build switched off comes back; clusters and wgmma stay off.
- hybrid.cu: the K4/K5 GDN block compiles on sm_89; the 2-CTA cluster NORM form is compiled out there.
- inkling2_gpu.cu: two kernels with >48 KB static shared memory fail closed (`__trap`) on sm_89 (not an Ada route).

## Step 2: NVFP4 sel-matvec rounding pinned (kernels.cu, "BD")
- Gate failure on sm_89: sel_g(g=32,rows=4) != v3 in ~30% of outputs (harness tools/selg_bits*.cu).
- Measured: v3 is bit-identical across sm_89 and sm_120a; sel_g drifts only on sm_89 (compiler contraction).
- tools/variant.py mode BD (q4e_dot8 as an explicit fma chain; combine = fma(s_hi, d1, s_lo*d0)) reproduces sm_120a bits exactly
  for v3 and sel_g on the 5090, and makes sel_g == v3 on the 4090. Other forms (A, AD) change sm_120a bits.

## Evidence
| check | result |
|---|---|
| qwen4exp_gpu_gate sm_89 (4090) | EXIT 0, 40 PASS |
| qwen4exp_gpu_gate sm_120a (5090, BD build) | EXIT 0, 40 PASS (gpu-gate-sm120a-bd.log) |
| real gate sm_120a BD vs branch head | logits bit-identical, max abs 0 (real-gate-sm120a-bd-vs-head.log) |
| real gate sm_89, experts on card, mapped n-gram | argmax 10/10 vs transformers; per-layer error <= 5090 on 42/42 records (ada-gate.log, tools/cmphidden.py) |
| 4090 vs 5090 head logits | mean KL 0.00011, max 0.00103, top1 10/10 (kl-ada-vs-bw-head.txt) |

Host RAM: `--host-nvfp4-banks` (the 5090 24 GB layout) OOMs the 24 GB box at load (24.0 GB anon RSS); device-resident experts load fine.
Budget/roofline: budget.txt (tools/budget.py): BF16-dense decode reads 5.2 GB/token -> 184 tok/s ceiling at 959 GB/s.

## Step 3: port fixes found by the server (2026-12-14)
- Expert residency flag MEMRA_Q4E_EXPERTS=host|device (server hardcoded host banks; OOM on the 24 GB-RAM box).
- portable_mma_gated() false on Ada (memra_ada_mma): sm_80-class tensor-core paths (masked FA prefill, GDN K2, FA twins) on; MMQ archive routes keep the portable answer (portable_mmq_gated). fatbin census sm_89 OK (3 declared exceptions, gdn_chunk_state_output_norm_mma refused on Ada before lookup).
- ldmatrix .shared: 13 asm sites passed a 32-bit shared address to state-space-less (GENERIC) ldmatrix. Works only where the generic shared window's low 32 bits are 0; on this VM they are not (minimal repro tools/ldsm_repro*.cu faults; SASS subtracts c[0x0][0x18] twice). Fix tools/ldsm_shared.py. sm_120a: masked FA outputs bit-identical old/new (seeded, 3 shapes, both kernels), GPU gate 40/40, real-gate logits bit-identical to head. sm_89: both gates pass, masked FA runs.

## Competitor bar on this box (engine_probe, sampled 1.0/0.95/20, 384 tok, median of 3)
| engine | short c1 | short c2 agg | 30k TTFT | 30k decode |
|---|---|---|---|---|
| NInfer-4090 lowram, plain | 211 | 233 | 2.60 s | 202 |
| NInfer-4090 lowram, MTP3 | 205 | 291 | 2.68 s | 233 |
| memra sm_89 first run (trunkw8 server default, device experts, chunk 4096) | 111 | 158 | OOM | - |
Published elsewhere (research report ~/bench-runs/research/qwen4-4090-competitor-techniques.md, mini): QEngine one user report 352/538 sampled spec, 425->953 agg 1->16 streams; llama.cpp 146 plain / 287 MTP4.

## Decode anatomy (nsys, decode-anatomy-ada-dec.txt, tools/decode_anatomy.py)
8.23 ms/step: 6.59 kernel busy, 1.64 idle; 1205 kernels/step. w8 trunk matvecs 2.39 ms, HC 1.39 ms, experts 0.90 ms (~630 GB/s), quantize_q8_1 0.27, topk 0.23.
graph seam: 7.7 -> 7.2 ms/token (129 -> 138 tok/s), continuation identical.

## trunkw8 vs BF16 trunk (10 probe rows)
KL(bf16 || w8) mean 0.0066 max 0.0226; error vs transformers goldens mean_abs 0.1393 -> 0.1489. 4090 bf16 vs 5090 head: mean KL 0.0023. Owner rule BF16 dense kept for the 4090 path.


## llama.cpp on this box (b13272 77e37107, Avifenesh NVFP4-Q6K GGUF, -ctk/-ctv q8_0, 2 slots; clean re-run)
plain: short c1 127.1, c2 agg 178.9, 30k TTFT 4.29 s / 121.8. MTP draft (card flags): short c1 120.0, c2 agg 139.4, 30k 7.08 s / 128.9. (First runs discarded: subshell kill left the plain server up; overlapped a gate run.)

## Byte accounting (tools/dense_families.py -> dense-families.txt)
BF16 dense incl lm_head 4.315 GiB = 4.63 GB/token; HC down/up 640 MiB of it. BF16 matvecs ~870 GB/s (91%), HC ~450 GB/s, experts ~630 GB/s.

## MTP on the 4090 (BF16 trunk, graph seam, draft trim 32768, sampled seed 7, rung 256)
k=1 110.9 tok/s acc 0.658 | k=2 116.8 acc 0.535 | k=3 93.4 acc 0.359 (plain graph decode ~114).
k=2 cycle anatomy (spec2-anatomy.txt): 14.6 ms wall, 10.1 busy, 4.5 idle; dense verify read once (qmatvec_bf16w_mt 4.5 ms), experts 1.64, HC 1.54.
Ladder rung 600 OOMs: step-pool logits buffer [rung, vocab] f32 = 596 MB (qwen4exp_gpu.rs:1102 take_f32 reserve) - harness artifact.

## Local-only artifacts (not in git, > 1 MB)
nsys traces and their sqlite exports (ada-dec, ada-bfdec, ada-spec2), probe-logit dumps (probe-logits-*.bin, pl-*.bin) on the linux worktree. Text receipts copied from the 4090 box: receipts-box/ (engine_probe logs for NInfer, llama.cpp, memra; gate logs and tsv receipts).

## Next session
- Fidelity panel (gate --panel, tools/panel_kl.py; panel-288 at 1024-token chunks, ~0.9 s/prefix): FP8 mapped vs NVFP4 in-RAM n-gram table vs trunkw8, KL vs the BF16 reference. Decides the n-gram residency (spec k=2 158 tok/s with the table in RAM vs 112 SSD-mapped) under the golden KL gate.
- Static memory plan (2048-chunk prefill OOMs beside device-resident experts), MTP in the server route, HC kernels at bandwidth, prefill.
