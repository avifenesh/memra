# Card conditions around the RTX 5090 Laptop perf cell of 9bced2e6b8af

Receipts for the record next to this directory, `9bced2e6b8af-rtx5090-perf` (the sampled cut of the Qwen4 route told to verify). They are not part of the record's payload manifest; the gate does not read them.

The battery and serving cells are in `9bced2e6b8af-rtx5090-battery-serving`. The perf cell ran as its own record, on a card that had cooled to 56 C.

| | |
|---|---|
| window (2026-12-27, Jerusalem time) | 15:57:52 to 16:00:52 |
| platform profile | balanced, peak draw 160.6 W, software power cap active under load |
| Ornith-1.5-35B-A3B | +0.03% (A 226.78, 225.81, 225.33; B 226.12, 225.88, 225.45 tok/s) |
| Qwen3.8-27B | +0.55% (A 47.75, 46.86, 46.70; B 47.43, 47.12, 46.84 tok/s) |
| verdict | pass, the arms overlap on both models, first run of this cell |

The percentages are the record's median deltas, candidate (B, `9bced2e6b8`) against base (A, `dbecd40e61`). The Qwen3.8 rates of both arms fall as the card heats from 72 to 87 C. One sample of 97 under load, in the last run, had a thermal slowdown flag active.

- `clocks-1hz.csv`: temperature, clock, power, utilization, memory and throttle flags once a second.
- `arms.tsv`: one row per run, over its samples above 50% utilization.
