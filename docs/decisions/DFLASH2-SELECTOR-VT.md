# DFlash2 selector-confidence verify window (`Confidence { tau: 0.25 }`) (2026-12-01)

**Status:** adopted. Head-less DFlash2 checkpoints on the DSpark/DFlash route now default to
cumulative selector-confidence verify-window sizing (`DsparkVtPolicy::Confidence { tau: 0.25 }`)
using the candidate selector's pre-sample top-1 softmax probability (`q_chosen` on greedy
rounds, row max of `q_rows` on sampled rounds). Receipts:
[`research/dflash2-selector-vt-20261201/`](../../research/dflash2-selector-vt-20261201/).

## Question

On checkpoints carrying an external accept-rate head (`confidence_head.*`), `DsparkVtPolicy`
already sizes each round's verify window `vt` from per-slot acceptance predictions. DFlash2
checkpoints do not carry an external accept-rate head, so `DsparkVtPolicy::resolve(false)`
fell back to the reactive `Ladder` (`vt = (m_prev + 2).clamp(3, vt_cap)`) while
`dflash2_propose_greedy_q` and `dflash2_propose_sampled` already computed calibrated per-slot
candidate-selector softmax probabilities and discarded them for window sizing.

On an RTX 5090 Laptop GPU running Qwen3.8-27B NVFP4 + Q5_K with `q38-dflash2` (block size 8,
`nd = 7`), measured round latency scales linearly with verify width (`T(2..8) = 52.6, 56.4,
58.7, 62.1, 65.4, 68.9, 73.5 ms/round`, slope ~3.38 ms per verified token). Fixed `vt = 8`
achieves 3.820 tokens/round but spends ~10 ms/round verifying low-probability tails; reactive
`Ladder` cuts round time to ~60.5 ms/round but lags by one round and drops acceptance to
3.143 tokens/round.

## Measurement

Qwen3.8-27B NVFP4 + Q5_K with `q38-dflash2` (`q4` default drafter precision, official Qwen3.8
chat template), one RTX 5090 Laptop GPU, 24 dev prompts (8 code/inference, 8 math, 8 general)
x 512 max new tokens (12,091 generated tokens per pass), `bs = 1`, 3x interleaved passes in
rotated order (`ladder`, `fixed_8`, `qcum_0.25`, `econ_0.98_45.6_3.38+o7_0.02`; 12 passes
total, covering both initial and warm steady-state regimes). All 12 passes emitted bit-identical
token streams across all 24 prompts.

| Arm | Avg `vt` | Tokens/round | 3 runs (overall tok/s) | Median tok/s | vs `ladder` | vs `fixed_8` | Prompts won |
|---|---:|---:|---|---:|---:|---:|---:|
| `ladder` (prior default) | 4.32 | 3.143 | 52.01, 51.90, 51.27 | 51.90 | baseline | +0.5% | - |
| `fixed_8` (`MEMRA_DFLASH_ADAPT=0`) | 8.00 | 3.820 | 51.85, 51.39, 51.63 | 51.63 | -0.5% | baseline | - |
| `qcum_0.25` (adopted default) | 4.88 | 3.565 | 57.20, 57.25, 55.84 | 57.20 | +10.2% | +10.8% | 24 / 24 |
| `econ_0.98_45.6_3.38 + o7_0.02` | 5.49 | 3.720 | 57.72, 57.86, 56.84 | 57.72 | +11.2% | +11.8% | 24 / 24 |

Per-domain median tok/s for `qcum_0.25`:
- Code / inference: 47.6 -> 52.0 tok/s (+9.3% vs `ladder`, +11.7% vs `fixed_8`)
- Math: 55.5 -> 62.2 tok/s (+12.1% vs `ladder`, +8.5% vs `fixed_8`)
- General: 53.1 -> 58.1 tok/s (+9.4% vs `ladder`, +11.5% vs `fixed_8`)
- Prompt range: +1.7% to +16.5% vs `ladder`, +2.3% to +18.6% vs `fixed_8` (zero regressions).

Exactness gates on the shipping binary (RTX 5090 Laptop GPU):
- `dspark_q38_gate`: ALL EXACT under default (`Confidence { tau: 0.25 }`), `MEMRA_DSPARK_VT=ladder`,
  and `MEMRA_DFLASH_ADAPT=0`.
- `dspark_sample_gate`: `t0` kill-switch EXACT, `tiny` continuity EXACT (3/3 seeds), and `hist`
  two-sample chi-square (2,000 seeds/arm, `T = 0.8`) PASS on all 4 positions (using pre-sample
  row max of `q_rows`, independent of the sampled token at slot `p`, so Leviathan/Chen rejection
  sampling remains mathematically distribution-exact).
- `tools/dspark-serve-smoke.sh`: HTTP serve parity verified against spec-off across greedy,
  sampled, concurrent greedy, and mixed sampled+greedy waves.

## What was chosen and what was not

- **Adopted:** `DsparkVtPolicy::Confidence { tau: 0.25 }` as the default for head-less DFlash2
  checkpoints across both standalone (`generate_spec_dspark`) and HTTP serving
  (`DsparkSpecSession`), reusing the existing `MEMRA_DSPARK_VT`, `MEMRA_DSPARK_VT_TAU`, and
  `MEMRA_DFLASH_ADAPT=0` seams with zero new flags and zero hardware-specific constants.
- **Not adopted in this change:**
  - Hardware-fitted linear cost model `econ_0.98_45.6_3.38` (+0.9% over `qcum_0.25`): bakes
    RTX 5090 ms-per-token timing constants (`45.6 + 3.38 * v`); keeping `qcum_0.25` avoids
    hardware-keyed constants while capturing >90% of the gain with zero risk on other devices.
  - Online 7-float selector bilinear scaling (`online7`, +1.0% standalone acceptance gain on
    NVFP4 greedy): introduces cross-round mutable state and has not been evaluated on BF16
    targets or sampled (`T > 0`) decoding; deferred to its own lane if needed.
  - Discrete candidate-set TAGE bias tables, surface n-gram rerankers, 256-d hidden-state
    additive/linear residuals, and continuous hidden-state cosine memory: all capped at <= 0.2%
    net flips or overfit on held-out prompts (rejected).

## Rollback

Set `MEMRA_DSPARK_VT=ladder` for the prior reactive ladder, or `MEMRA_DFLASH_ADAPT=0` for the
fixed `vt_cap` window. Both existing seams remain intact.
