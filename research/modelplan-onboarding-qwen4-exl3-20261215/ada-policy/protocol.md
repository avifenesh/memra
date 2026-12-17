# Admission after a parallel Tether block

This is an exploratory CPU replay of frozen greedy trajectories, not a
throughput measurement. Keep the published BF16/Q8 EXL3 target, complete
shared head, Tether v4 K4, nonempty prefixes and known-token boundary. No
MTP tensors in Tether. Compare with MTP K3 per-step q35 only where there
are actual measured controls. No switch in a live request.

* Reconstruct all 689 unique q35 short round starts from the eight full
  plain-path inspections and verify every Tether boundary in the target
  graph campaign. Contrast first-slot coverage, unary and selected hits at
  visited and skipped positions. The repeated reverse order is not a new
  prompt. On the same anchors count how often MTP committed more or less,
  and whether its extra progress even exists in the Tether proposal path.
* Estimate full round costs solely from the disjoint 14 historical
  requests × three repetitions. Include draft, target, rewind and host
  work. Price by admitted width, first / second / later use within each
  request and full vs partial acceptance. Use medians and retain the
  observed counts. Charge a real plain tail. Validate on short q35 times;
  cross-check eager relative costs with the independent interleaved
  primed fixed, 4.5 and q35 comparison, plus the q15 trace if it matches.
* Each of eight folds fits scores on the other seven unique prompts.
  The score for j useful proposals is the cumulative top-16 confidence.
  Calibrate the logit of each prefix separately by logistic intercept
  and slope with a fixed ridge penalty of one towards the identity
  (scores clipped at 1e-5 and 1−1e-5). Clamp later probabilities to
  earlier survival. Compare training on all available plain positions
  and training on actual q35 round starts, including counterfactual
  slots on the inspected path. Score Brier loss on held-out q35
  anchors with a known label and a legal proposal. Also compare raw,
  all and visited calibration for the same .35 cutoff and expected
  (one plus prefix survival sum) / steady full-round cost using the
  fitted width prices. Charge actual capture phases during evaluation.
* Roll each policy from position one using only currently available
  confidence. Evaluate on the new starts it actually visits. Never
  assume identical admission counters after a decision changes. Record
  computed, admitted, accepted and plain steps, per-prompt totals and
  prompt-clustered geometric relative rates. Never claim simulated tok/s.
* For a nonimplementable ceiling, optimize a clairvoyant path with all
  four prefix choices, exact remaining length, graph-use counters and
  true accepted prefix lengths. Can the selector path alone close the
  round gap? Check sensitivity to evaluating with each single repetition
  of the cost model. Preserve negatives and failure cases. These exploratory
  folds reuse the short prompts that originally selected q35. No new
  engine switch or hardware conclusion without independent qualification.
