# Which Tether misses could a wider verifier recover?

I would keep the cumulative 0.35 cutoff for the next hardware comparison. On eight short Qwen4 prompts, MTP advanced farther at 116 shared starts. **Only 12 of those 116 gaps closed by admitting more of the same Tether draft.** At 86 of the other 104, the correct token was already among Tether's 16 candidates at the first wrong slot. That makes the selector worth testing before another cutoff sweep.

This is an exploratory CPU replay of [recorded greedy continuations](tether/ada-inspect/inspect.jsonl) and [separate Tether and MTP runs](ada-1216/verify-graph/). The new policies have no GPU timing. The target was the [published 24 GB EXL3 checkpoint](README.md#artifacts), BF16 trunk, Q8 KV and index, full shared vocabulary head, chunk 128, no TF32 override. Tether v4 computed up to four proposals together with MTP absent. MTP generated up to three sequentially in another process. Both used the [original 0.35 policies](ADA.md#when-to-stop-drafting).

## The drafter sees harder positions than the plain run

The [inspection](TETHER.md#paying-for-fewer-verification-rows) recorded every position with a next-token label. A speculative round starts only after the previous round has committed its accepted prefix plus one target token. A long correct run skips many easy decisions.

| First proposal | Positions | Correct ID in top 16 | Raw head winner correct | Selector correct | Mean confidence |
|---|---:|---:|---:|---:|---:|
| All plain positions | 1,528 | 1,420 | 1,082 | 1,071 (70.09%) | 75.44% |
| Actual Tether round starts | 689 | 612 | 418 | 409 (59.36%) | 69.13% |
| Other positions, including plain tails | 839 | 808 | 664 | 662 (78.90%) | 80.61% |

I counted each prompt once. The second pass repeats the same input in reverse order. The observed round starts, verification widths, acceptances and terminal steps reproduced for all 96 short Tether requests across three processes and both target graph settings.

At 425 positions both drafters started from the same committed prefix. Tether emitted more tokens at 71, MTP at 116, and they tied at 238. I counted actual output increments because MTP can exhaust the budget without emitting a final bonus. Across the 116 MTP wins, the one-round deficit summed to 188 tokens. A wider Tether prefix could recover 19 at those starts. The next start would then move, so 19 is a local diagnostic, not a sequence-level gain.

Among the 104 remaining misses, the first disagreement was at slot one 71 times, slot two 15 times and slot three 18 times. The correct token ranked first by the unconditioned head 15 times, second 34 times, third 21 times and fourth six times. It ranked fifth through sixteenth ten times and was absent 18 times. This uses only the first wrong slot, where the preceding draft tokens still agree with the target. It doesn't tell us how to choose the right alternative.

I then [tested using the head winner for the last admitted proposal](SELECTOR.md). The best simple rule saved eight simulated iterations across the eight prompts, but its interval included a slowdown. I kept the selector.

## Better calibration did not establish a faster policy

[Tether's confidence](../../crates/memra-spec/src/dspark.rs) is a softmax over 16 candidates. I multiplied the scores, rounding each product to FP32, and tested whether the entire prefix matched. A label was usable only if the output budget also left room for a bonus. Each fold fit on seven unique prompts and evaluated the eighth. The short prompts had already been used to choose 0.35, so this is a development comparison.

| Prefix | Matches at eligible starts | Raw mean | Recalibrated on starts | Brier loss: raw / all positions / starts |
|---|---:|---:|---:|---:|
| 1 | 409 / 689 | 69.13% | 59.69% | .15632 / .14583 / .14501 |
| 2 | 250 / 687 | 44.87% | 36.03% | .11773 / .10991 / .11040 |
| 3 | 155 / 680 | 29.38% | 22.58% | .08484 / .08161 / .08203 |
| 4 | 96 / 675 | 20.09% | 14.41% | .06500 / .06115 / .06135 |

Brier loss is mean squared probability error. Lower is better. I fit one logistic correction per prefix length, with a unit penalty toward the identity, then limited each prediction to the preceding prefix probability. Fitting only on starts brought the means closer, but fitting on all eligible positions gave slightly lower losses for lengths two through four.

I replayed each policy from its own new positions. A cutoff keeps at least one proposal. The rate policy chooses the width that maximizes `(1 + sum of prefix probabilities) / expected round time`. It uses the steady cost of full acceptance or rejection weighted by the last prefix probability. The simulator charges the realized outcome and the actual visit number for each width. Every policy computes the full available draft before choosing a prefix.

| Policy | Estimated rate change vs 0.35, eager | Estimated rate change vs 0.35, target graph |
|---|---:|---:|
| Verify all four when available | −10.91% | −10.75% |
| Raw cutoff 0.15 | −2.50% | −2.79% |
| Original fixed cost 4.5 | −1.23% | −1.08% |
| Rate, raw probabilities | −1.46% | −1.34% |
| Cutoff 0.35, fit on all positions | −0.45% [−1.11, +0.39] | −0.34% [−0.99, +0.49] |
| Cutoff 0.35, fit on starts | −0.32% [−1.10, +0.67] | −0.19% [−0.97, +0.79] |
| Rate, fit on all positions | −0.01% [−0.84, +1.08] | +0.15% [−0.54, +1.03] |
| Rate, fit on starts | +0.23% [−0.43, +0.95] | −0.03% [−0.68, +0.75] |

With the graph, fitting the rate policy on starts saved three rounds (689 → 686) but increased verified proposals from 1,354 to 1,428. It accepted 838 instead of 835, with four plain tails in both cases. Fitting the time model on one repetition at a time gave −0.08% to −0.03%. These differences are smaller than the model's typical error. The 95% intervals resample eight prompt log ratios 20,000 times, holding fitted policies and cost tables fixed. They describe prompt sensitivity, not uncertainty in training or hardware performance.

## What the cost model charges

I used only [14 different historical requests](tether/ada-cross/inputs.jsonl) to estimate round times. Each of three processes supplied 2,455 speculative rounds and six plain tails per mode. I differenced consecutive wall timestamps, starting at first-token latency. That includes the draft, target, host work and any rewind. I split each admitted width by full or partial acceptance and by first, second or later use in the request. Graph capture happens on the second occurrence. The [temperature samples](ada-1216/verify-graph/gpu.csv) cover 35.62–76.58 °C, including load and gaps.

| Admitted proposals | Target rows | Eager ms, full / partial | Graph ms, full / partial |
|---:|---:|---:|---:|
| 1 | 2 | 12.48 / 12.66 | 11.76 / 11.94 |
| 2 | 3 | 13.38 / 13.56 | 12.67 / 12.85 |
| 3 | 4 | 14.62 / 14.77 | 13.93 / 14.07 |
| 4 | 5 | 16.20 / 16.31 | 15.47 / 15.59 |

These are medians after the second use, with 309–1,854 observations per cell. The [receipt](ada-policy/summary.json) gives every count and median, keyed by `proposals:visit:full` where visit 0 is first, 1 second and 2 later. The median absolute difference between predicted and measured 0.35 decode time over the eight short prompts was 0.19% eager and 0.38% with the graph. Each measured prompt time used the median of six observations. The model doesn't price a new controller's implementation overhead.

As a further check, the [primed eager comparison](ada-1216/ple-ab/) measured −10.52% for fixed K4 and −1.27% for cost 4.5 versus 0.35, compared with the model's −10.91% and −1.23%. That separate comparison used five processes, both prompt orders, prefetch off and [35.11–71.12 °C](ada-1216/ple-ab/gpu.csv). An [earlier single sweep](ada-1216/admission-control/tether4.jsonl) measured −2.67% for 0.15. I have no temperature series for that sweep.

## How much room is left?

I let an oracle see every future match and choose any nonempty prefix of the same K4 path. Dynamic programming tracks the position and the first two uses of each width. It can choose a shorter correct prefix to land on a better next start. Minimizing time this way gave an estimated 9.47% graph rate advantage over 0.35. This requires the answers in advance.

Minimizing iterations instead took 652, including plain tails, versus 693 for Tether 0.35 and 646 recorded for MTP. The six-iteration gap is sensitive to the end of the request: assuming perfect predictions on every shortened block drops the oracle to 643. The inspection supplies four slots at every position, while real drafts shorten near the limit. The observed controls agreed there; unobserved paths are assumptions. Iteration count alone also ignores the work per round.

## Reproduce on CPU

From this directory with Python 3.12, without model weights:

```sh
python tools/test_ada_prefix_policy.py
python tools/ada_prefix_policy.py
```

The [replay](tools/ada_prefix_policy.py) verifies 39 input files against the [Tether](tether.sha256) and [Ada](ada-1216.sha256) manifests. It reconstructs the paired schedules, checks control continuations against plain decoding and compares every result with the saved receipt. The [tests](tools/test_ada_prefix_policy.py) include exhaustive small paths, altered counters and a check that changing a held-out prompt cannot change its fitted predictor. See the [analysis plan](ada-policy/protocol.md) for the scope. The perfect-tail diagnostic was added after the first replay.
