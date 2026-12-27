# Qwen4 sampled drafts are cut on the draw, and verify is told (2026-12-26, measured 2026-12-27)

**Status:** adopted for exactness, cutoffs unchanged. Receipts:
[`research/qwen4-exact-cut-20261226/`](../../research/qwen4-exact-cut-20261226/). Follows the row-maximum
rule of c837a726cb (memra#673, memra#412) on the MTP and GLM routes.

## Question

The Qwen4 route shortens a sampled draft where the product of the drawn tokens' probabilities falls below
a cutoff. Verify did not know, so sampled output did not follow the target. Which rule replaces it, and do
the cutoffs tuned on the old sampler still hold?

## Chosen

- **Keep the cut, tell verify.** The tokens a slot would keep are known before it is drawn. Verify zeroes
  the rest of the row, accepts kept tokens with `min(1, p/q)` and draws rejections and dropped slots from
  the residual. The output is the target's for any keep set fixed before the draw. On an RTX 5090 Laptop GPU the
  speed change was 0.0% [-1.6, +1.6] for the fine-tuned DFlash2 at 0.6, -1.0% [-2.3, +0.3] for the published
  one at 0.3 (95% intervals over prompts only, three seeds). Tether at 0.2 commits the same tokens per round, 0.0%
  [-1.7, +1.7]. Its speed read +0.5% [-0.9, +2.0], and most of that is the card's clock: about -0.6% when scaled by it.
- **The same cutoffs:** DFlash2 0.3, Tether 0.2, 0.6 for the fine-tuned drafter in the 4090 recipe.
  - On that laptop GPU 0.8 and 0.55 measured +2.0% [-0.4, +4.4] and +1.0% [-1.8, +3.9] over 0.6 and 0.3. Two seeds, and
    neither interval excludes zero.
  - The gain is specific to the card. A higher cutoff pays when a verified row is expensive next to the rest of the round.
    That laptop GPU spends 2.9 ms per row on a base of 7.6. The recorded 4090 rates put it near 1.25 on 5. Replayed at
    that ratio, the cutoffs in use are within 0.4% of the best, and 0.8 and 0.55 are slightly slower than they are.
  - Tether at 0.1 was not measured: those runs decoded almost everything without Tether (receipt).
- **`MEMRA_Q4E_SPEC_RS` stays on.** Soft drafts against the greedy draft with sample-match verify, both exact now:
  inconclusive to slightly positive, +2.0% [+0.1, +4.1] for the fine-tuned DFlash2 at 0.6 on the laptop GPU. The two
  seeds gave +4.0% and +0.1%.
- **No flag.** The old rule has no use: it was wrong at the cutoffs in service.

## Not chosen

- **Row maximum** (the MTP and GLM rule): also exact, with verify unchanged. It cannot react to an unlikely
  draw, so it verifies slots that have little chance. Replayed on traces of real text, each rule at its best cutoff, it is
  0.2% [-0.4, +0.1] behind for the fine-tuned drafter and 0.8% [-1.1, -0.5] behind for the published one.
- **Cutoff 0**: exact under the old code too, but verifies every slot. The replay puts it 36 to 38% behind.
- **New cutoffs keyed on the laptop GPU:** the recipe is for the 4090, and the evidence above is not enough for a default.

## Reopen when

An RTX 4090 is available: run the domain table and a cutoff sweep on the fixed code.
