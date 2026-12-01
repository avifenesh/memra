# DFlash2 selector-confidence verify window (`2026-12-01`)

**Verdict:** adopted as default for head-less DFlash2 checkpoints (`DsparkVtPolicy::Confidence { tau: 0.25 }`).
Decision record: [`docs/decisions/DFLASH2-SELECTOR-VT.md`](../../docs/decisions/DFLASH2-SELECTOR-VT.md).

## Conditions
- Hardware: one RTX 5090 Laptop GPU (sm_120a, CUDA 13.5, `gpulock` exclusive hold).
- Model: `Qwen3.8-27B-NVFP4-Q5K-mtp.gguf` + `q38-dflash2` (`MEMRA_DFLASH_PREC` unset = `q4`,
  official Qwen3.8 chat template via `MEMRA_CHAT=1`, `bs = 1`).
- Prompt suite: 24 dev prompts (8 code/inference, 8 math, 8 general), `max_new = 512`
  (12,091 generated tokens per pass), 3x interleaved rotated passes (`full24_3x.jsonl`).

## Summary of measured results

### 1. Per-`vt` latency curve and screening (`curve_screen.jsonl`, 6 prompts x 256 tokens)
- Measured round latency `T(2..8)`: `52.60, 56.42, 58.71, 62.06, 65.35, 68.87, 73.50 ms/round`
  (linear slope ~3.38 ms per verified token).
- `ladder`: 57.99 tok/s; `fixed_8`: 60.06 tok/s; `qslot_0.50`: 64.40 tok/s (+11.1%);
  `qcum_0.25`: 64.95 tok/s (+12.0%); `econonline_0.05`: 65.60 tok/s (+13.1%);
  `econonline_0.05 + o7_0.02`: 66.46 tok/s (+14.6%).

### 2. Full 24-prompt 3x interleaved validation (`full24_3x.jsonl`, 12 passes, all bit-identical)
- `ladder` (prior default): runs `52.01, 51.90, 51.27`, median **51.90 tok/s** (`avg_vt 4.32`, `3.143 tok/rd`).
- `fixed_8` (`MEMRA_DFLASH_ADAPT=0`): runs `51.85, 51.39, 51.63`, median **51.63 tok/s** (`avg_vt 8.00`, `3.820 tok/rd`).
- `qcum_0.25` (adopted default): runs `57.20, 57.25, 55.84`, median **57.20 tok/s** (`avg_vt 4.88`, `3.565 tok/rd`),
  **+10.2% vs `ladder`**, **+10.8% vs `fixed_8`**, **24/24 prompts faster** (min +1.7% / +2.3%, max +16.5% / +18.6%).
  Domains: code/infer +9.3% (+11.7% vs fixed_8), math +12.1% (+8.5%), general +9.4% (+11.5%).
- `econ_0.98_45.6_3.38 + o7_0.02` (not adopted in this PR; hardware-specific constants + mutable online state):
  runs `57.72, 57.86, 56.84`, median **57.72 tok/s** (+11.2% vs `ladder`, +11.8% vs `fixed_8`, 24/24 prompts).

### 3. Shipping-binary GPU gates
- [`dspark_q38_gate.log`](dspark_q38_gate.log): `ALL EXACT` under naked default (`Confidence { tau: 0.25 }`,
  75.5 tok/s), `MEMRA_DSPARK_VT=ladder` (72.3 tok/s), and `MEMRA_DFLASH_ADAPT=0` (71.6 tok/s).
- [`dspark_sample_gate.log`](dspark_sample_gate.log): under naked default (`Confidence { tau: 0.25 }`),
  `t0` kill-switch `EXACT`, `tiny` continuity `EXACT` (3/3 seeds), and `hist` 2,000-seed two-sample
  chi-square at `T = 0.8` `OK` on all 4 positions (`X2 = 45.3, 70.9, 59.7, 75.8` vs 99.9% bounds
  `90.6, 112.4, 95.8, 99.7`). Note: the pre-existing `t0+penalties` refusal check reports `FAIL`
  because `MEMRA_DSPARK_GREEDY_PENALTY` is default-ON since 2026-09-07 (unrelated to `vt`).
- [`dspark_serve_smoke.log`](dspark_serve_smoke.log): `dspark-serve-smoke: ALL GREEN` with
  `verify-window=Confidence { tau: 0.25 } (signal dflash2 selector-q, MEMRA_DSPARK_VT unset)` logged
  on both `serve-on` and `serve-low1` boots; all 3 greedy classes byte-identical to spec-off, sampled
  rejection-verify engaged, concurrent LOW=2 and sampled-first stacking teeth passed.

## Raw files
- [`curve_screen.jsonl`](curve_screen.jsonl)
- [`full24_3x.jsonl`](full24_3x.jsonl)
- [`dspark_q38_gate.log`](dspark_q38_gate.log)
- [`dspark_sample_gate.log`](dspark_sample_gate.log)
- [`dspark_serve_smoke.log`](dspark_serve_smoke.log)
