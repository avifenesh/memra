# Qwen4 sampled drafts are cut on the draw, and verify is told (2026-12-26)

**Status:** adopted for exactness. The cutoffs are to be retuned. Receipts:
[`research/qwen4-exact-cut-20261226/`](../../research/qwen4-exact-cut-20261226/). Follows the row-maximum
rule of c837a726cb (memra#673, memra#412) on the MTP and GLM routes.

## Question

The Qwen4 route shortens a sampled draft where the product of the drawn tokens' probabilities falls below
a cutoff. Verify did not know, so sampled output did not follow the target. Which rule replaces it?

## Chosen

- **Keep the cut, tell verify.** The tokens a slot would keep are known before it is drawn. Verify zeroes
  the rest of the row, accepts kept tokens with `min(1, p/q)` and draws rejections and dropped slots from
  the residual. The output is the target's for any keep set fixed before the draw.
- **The same cutoffs for now.** Draft lengths follow the same rule as before.
- **No flag.** The old rule has no use: it was wrong at the cutoffs in service.

## Not chosen

- **Row maximum** (the MTP and GLM rule): also exact, with verify unchanged. It cannot react to an unlikely
  draw, so it verifies slots that have little chance. Not measured against the chosen rule yet; the receipt
  says when it is.
- **`MEMRA_Q4E_SPEC_RS=0`** (greedy draft, sample-match verify): exact and still available. Recorded slower
  on one seed, against the old rule, so that comparison has to be repeated.
- **Cutoff 0**: exact under the old code too, but verifies every slot.
