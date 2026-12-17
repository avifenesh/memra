# Should Tether use the raw head winner for a single proposal?

I kept the existing selector. Replacing its pick when the verifier admitted exactly one proposal saved eight iterations in a CPU replay of eight short prompts. The estimated rate change with the target graph was **+1.06% [−0.20, +2.40]**. Five prompts improved, one tied and two regressed. The interval includes a slowdown. None of the implementable rules passed the [screen](ada-selector/protocol.md) for a hardware test.

## Where the two picks disagree

On the [published Qwen4 24 GB target](README.md#artifacts), Tether v4 applies a predecessor-conditioned correction to the [top 16 raw scores](../../crates/memra-engine/src/qwen4exp_gpu/tether.rs) at each slot. The chosen token conditions the next choice. Changing the first choice and reusing the recorded second choice would test a path the selector never took.

Instead I waited until the [cumulative 0.35 cutoff](PREFIX.md) had selected a nonempty prefix and changed **only its last token**. I counted a disagreement only if the preceding proposals all matched. The first table uses the same 689 recorded round starts for both choices.

| Proposals admitted | Reached disagreements | Head alone correct | Selector alone correct | Both wrong |
|---:|---:|---:|---:|---:|
| 1 | 83 | 21 | 13 | 49 |
| 2 | 14 | 2 | 7 | 5 |
| 3 | 9 | 1 | 6 | 2 |
| 4 | 11 | 2 | 6 | 3 |

The direction reversed after one proposal. Leaving out one prompt at a time, all eight training folds favored changing the last token only when one proposal was admitted. The opposing cases are sparse, and the same development prompts motivated the rule.

## Starting each round from the new committed prefix

For each alternative, I replayed all eight paths from the first output token. The replacement changes which positions the controller visits next. With the one-proposal rule, 38 starts were new. Across its own 683 rounds, 80 predictions changed: 21 rescues, 11 losses and 48 cases where both choices were wrong. The net ten local rescues became eight additional accepted tokens after replay.

| Rule | Rounds + plain tail steps | Verified proposals | Accepted | Eager, estimated change | Graph, estimated change |
|---|---:|---:|---:|---:|---:|
| Original cutoff and selector | 689 + 4 | 1,354 | 835 | reference | reference |
| Raw winner for a single admitted proposal | 683 + 2 | 1,339 | 843 | +1.08% [−0.20, +2.44] | +1.06% [−0.20, +2.40] |
| Same, only if first confidence < .35 | 684 + 2 | 1,346 | 842 | +0.90% [−0.28, +2.19] | +0.90% [−0.27, +2.17] |
| Raw winner for the last proposal at every width | 684 + 3 | 1,345 | 841 | +0.82% [−0.14, +1.96] | +0.79% [−0.14, +1.92] |
| Raw winner only at widths above one | 690 + 5 | 1,360 | 833 | −0.25% [−0.62, +0.20] | −0.26% [−0.62, +0.19] |
| Reuse a matching previous block's raw prediction | 689 + 4 | 1,355 | 835 | −0.01% [−0.04, 0.00] | −0.01% [−0.04, 0.00] |
| Oracle: take the raw winner if correct, otherwise keep the selector | 674 + 2 | 1,329 | 852 | +2.19% [+0.83, +3.55] | +2.15% [+0.83, +3.48] |

The overlap rule uses only the immediately preceding computed block, and only when all tokens before its overlapping slot match the committed output and its raw winner is in the new top 16. It changed four picks. The oracle reads the answer and is only a diagnostic. It maximizes local hits, not global throughput.

The [inspection](tether/ada-inspect/inspect.jsonl) always records four proposals. Actual blocks can shorten near the output limit. Keeping the original selector on every shortened block changed the one-proposal estimate to +0.88% [−0.35, +2.24] eager and +0.86% [−0.34, +2.20] with the graph.

## Evidence and limits

This is a simulation of greedy ID decisions. It charges the [earlier measured full-round costs](PREFIX.md#what-the-cost-model-charges), including graph setup, rewind and plain tails, with no new implementation overhead. Those medians came from 14 separate histories, three processes per setting on an RTX 4090 at 35.62–76.58 °C including gaps. The eight short inputs supply the candidate paths and comparison labels. The 95% intervals resample eight prompt log ratios 20,000 times. They cannot establish generalization or speed on hardware.

The [replay](tools/ada_last_slot.py) checks both prompt orders, eager and graph controls, and every matched round against the [original raw runs](ada-1216/verify-graph/). The [receipt](ada-selector/summary.json) includes the widths, local changes, shared-start counts and per-prompt times. A zero in the width string is a final plain step. A null outcome means an earlier slot already failed. `one` and `vote` give identical trajectories. Run with Python 3.12 from this directory:

```sh
python tools/test_ada_last_slot.py
python tools/ada_last_slot.py
```
