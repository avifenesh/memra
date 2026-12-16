# Can the existing head improve the last admitted slot?

I saw a first-slot advantage for the raw head at the starts selected by
the cumulative 0.35 policy (418 vs 409). The last admitted slot was
different: preliminary counts favored the raw head at width one and
the conditioned selector later. The same eight short prompts motivated
this exploratory analysis. They cannot confirm a new default.

* Compare the original path with replacing just the last admitted token
  by the unconditioned head winner, first when exactly one proposal is
  admitted, then at every width, then only at widths above one. Also
  test width one with first-slot confidence strictly below 0.35. Keep
  the original FP32 cutoff and compute all four slots when available.
  These rules require no new weights or logits. The proposed ID must
  already be in the recorded full-head top 16.
* As a diagnostic, switch the last token only where the selected token
  is correct on fewer of the other seven prompts' reached disagreements
  than the head winner. Use one vote per event within each admitted
  width; tied or absent evidence keeps the selector. Hold out both
  passes of the eighth input. Do not select a probability threshold.
* Separately, at a one-proposal decision, test one alternative from
  the previous computed block. Use the previous raw winner at the
  overlapping position only if its own earlier proposal prefix was
  accepted through that position's predecessor. A mismatch makes the
  previous conditioned walk stale. Never read a prior inspection at
  a position that the simulated controller skipped.
* Recompute every path end to end and score it under the prior cost
  tables fitted on other inputs. Audit the original path against every
  short graph/eager control. Record matched-start rescues, losses and
  changes; report actual rounds, tails, width mix, accepted counts and
  the modeled time change on the new trajectories. Repeat with no
  changes on shortened blocks. Include a last-slot oracle restricted
  to choosing the selector or the head, with true labels for analysis
  only. Keep later-slot changes out of any branch whose conditioning
  would have changed. A branch gains no credit for the rest of a
  mismatched draft.
* Use all eight prompt clusters with the original bootstrap seed and
  20,000 draws. Only a positive lower prompt bound for both eager and
  graph and a point estimate above the typical control error justify
  advancing a rule to an independent GPU test. No native changes, new
  inference, or claims of measured throughput from this screen.
