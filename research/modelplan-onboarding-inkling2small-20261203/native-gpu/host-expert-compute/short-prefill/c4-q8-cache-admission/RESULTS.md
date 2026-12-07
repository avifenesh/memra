# Causal expert-cache admission on the fixed Inkling checkpoint

Memra's current decayed admission rule remains the choice for the 426-slot and 1,106-slot configurations. Across four disjoint calibration histories, none of eight alternate rules reduced mean late traffic for both configurations. With 1,106 slots, the best calibration rule added a prior from each user's last 64 prompt tokens. It saved 2.03% in calibration. On four held-out generated histories, median late traffic increased 0.42% across 33 correlated offsets. It improved nine offsets and consumed an extra 14.42 MB per four-token step on average. Through all 63 grants it saved 33.88 MB per burst on average. These figures measure cache traffic at the same selected experts, precision, placement and VRAM budget. [Replay results](results.json) · [Selection procedure](study.py)

| Cache | Selected calibration rule | Mean held-out late expert traffic, GB/step |
| --- | --- | ---: |
| 426 slots | Current decayed votes | 2.686 |
| 1,106 slots | Current decayed votes, reference | 1.980 |
| 1,106 slots | Decayed votes plus prompt prior | 1.994 |

The replay used Memra's native slot protection, victim selection and fill path. The independent reconstruction matched 399,168 native upload and retained-fill layer counters over both sizes in the held-out histories. Earlier grants supply the decayed history. The training windows use prompt tokens as a decode proxy and take their prior exclusively from the preceding 64 tokens. On held-out generated routes the prior comes from each conversation's real prompt. [Admission implementation](admission.rs) · [Native replay](replay.rs)

## Layers and transfer time

On the current resident-first engine the two marked C4 grants still expose a modeled 34.51 ms of transfers per four tokens even if each layer's compute and copies overlap perfectly at the measured link bandwidth. The mean ideal step time with the observed kernel durations is 88.55 ms, or 45.17 aggregate tok/s. The eight layers with the largest modeled transfer delays account for 31.66% of that 34.51 ms. Layers 12, 14 and 40 also appear among the eight largest traffic improvements for the 680-donor layout in the separate historical replay. Their combined modeled exposure on the live markers was 4.18 ms. [Layer-by-layer analysis](../c4-q8-residency-frontier/resident-layer-targets.json)

## Corrected live placement check

The previous four-user verifier treated all retained fills as pinned uploads. Those quantities differed in 62 of 63 archived grants. The revised check computes pinned retained bytes and gathered temporary bytes from the bank and deferral planners, and verifies total bytes and unique cache misses. It correctly identifies the short-context tier on all 63 grants and rejects independent changes to the miss, pinned-byte and gathered-byte counters. When the actual C4 route archive arrives, the wake will also compare tokens and all 48 layer transfer sizes against the current resident-first CUDA markers before pricing placement changes. [Verification receipts](../c4-q8-residency-frontier/live-protocol.json) · [Live analyzer](../c4-q8-residency-frontier/price_live.py)
