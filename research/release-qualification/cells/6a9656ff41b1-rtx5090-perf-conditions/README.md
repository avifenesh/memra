# Card conditions around the timed RTX 5090 Laptop perf cell of 6a9656ff41b1

These are receipts for the record next to this directory, `6a9656ff41b1-rtx5090-perf` (memra#1422, the move of the two rig lock files out of `/tmp`). They are not part of the record's payload manifest, and the gate does not read them.

The battery and serving cells of the same commit are in `6a9656ff41b1-rtx5090-battery-serving`. The perf cell ran as its own record, in its own lease, after the card had cooled from the battery.

## Summary

| | |
|---|---|
| window (2026-12-19, local) | 17:55:15 to 18:01:09 |
| arms | A = base 28b86b949b69, B = head 6a9656ff41b1, order A B B A A B per roster model |
| start | 60 C, 1-minute load 4.92, on AC power |
| host during the cell | busy with other work: mean run queue 18.7, 46% user CPU. AC online in every 5-second sample |
| platform profile | balanced. The lease asked for the performance profile; profile switching is turned off on this box, so it stayed balanced |
| Ornith-1.5-35B-A3B | +2.39% (A 220.59, 191.62, 212.95; B 219.88, 212.89, 218.03 tok/s) |
| Qwen3.8-27B | -0.23% (A 42.60, 42.43, 46.70; B 42.48, 42.50, 46.06 tok/s) |
| verdict | pass, no arm separation on either model |

The host was not quiet, and it shows in the absolute rates: one base Ornith run read 191.62 tok/s, and four of the six Qwen runs read about 42.5 tok/s where the last pair read about 46. The interleave puts both arms through the same load, and the verdict is the ratio of the arms. The absolute rates are not comparable with records taken on a quiet host.

## What was checked

A timed cell on this card is not banked when a thermal slowdown flag is active in more than 5% of an arm's samples, or when the card starts at 86 C or more. The card's throttle state was read before the cell, after it and once a second during it.

| reading | value |
|---|---|
| `sw_thermal_slowdown`, `hw_thermal_slowdown`, `hw_slowdown` | Not Active in all 353 one-second samples (arm A 0 of 185, arm B 0 of 167) |
| `sw_power_cap` | Active in 99 of the 353 samples. The card was at its power limit during decode, which voids nothing |
| temperature | 60 C at the start, peak 86.6 C in the last Qwen runs |
| power | peak 161 W |

This is the first take. No retake was needed.

## Files

- `throttle-before.csv`, `throttle-after.csv`: the card's throttle flags, temperature, power, utilization and clock right before and right after the cell.
- `throttle-1hz.csv`: the same once a second during the cell.
- `host-load-5s.tsv`: the host's run queue, CPU split and AC state every 5 s.
- `arms.tsv`: one row per run (end time, samples, samples with a thermal or hardware slowdown flag active, temperature range, peak power).
- `arm_conditions.py`: the script that joins the samples with the perf logs' end times to make `arms.tsv`. It is the script of `fc43c21e0781-rtx5090-perf-conditions` with one change: this driver reports the temperature in fractional degrees, so it rounds instead of parsing an integer.
