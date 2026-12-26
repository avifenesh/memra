# Qwen4 sampled drafts: the confidence cut skewed the output (2026-12-26)

Verdict: the Qwen4 server route's sampled drafts were not exact at the cutoffs it is served with. The cut removed a
drafted token because of the token that was drawn, and verify was not told. Fixed by telling it. The cut
keeps its rule and its draft lengths. Speed before and after, and the effect on real text, are not
measured yet.

## The fault

A sampled round draws token `x_j` from the drafter's distribution `q_j`, and verify accepts it with
probability `min(1, p/q)`. The route kept slot `j` only while `q(x_0) * ... * q(x_j)` stayed at or above
the cutoff. So an unlikely draw caused its own removal, and the slot was drawn again from the full target
row. Verify still divided by the uncut `q_j`.

One slot, no prefix, target equal to the drafter at (0.8, 0.2), cutoff 0.3: the first token is drawn 0.8
of the time and kept. The second is drawn 0.2 of the time, dropped, and redrawn from (0.8, 0.2). The first
token comes out 0.8 + 0.2 * 0.8 = 0.96 of the time at that slot. (The route always keeps its first slot,
so the smallest case it can reach has two slots; there the figure is 0.928.)

This is the fault memra#673 and memra#412 describe for the MTP and GLM routes, fixed there in c837a726cb.
The Qwen4 route was written later with the old form.

## The fix

Before slot `j` is drawn, the tokens it would keep are already known:
`K_j = { x : q(x_0) * ... * q(x_{j-1}) * q_j(x) >= cutoff }`, and every token at slot 0.
Verify now uses `q_j` with zero outside `K_j`:

- a kept token is accepted with probability `min(1, p/q)`;
- a rejection and a dropped slot are both drawn from `max(0, p - q_j * 1[K_j])`, normalized.

A token `x` in `K_j` comes out through acceptance with probability `min(p(x), q_j(x))`. The probability left
over, from rejections and drops together, is `1 - sum over K_j of min(p, q_j)`, which is also the mass of
that residual. So `x` comes out with probability `min(p, q_j 1[K_j]) + max(0, p - q_j 1[K_j]) = p(x)`.
This holds for any set fixed before the draw, so the cutoff can be tuned without touching exactness.

`memra_sampling::spec_stop::cut_on_draw` applies the cut and zeroes the rows.
`qwen4exp_gpu::admit` holds the accept walk both drafters share.

## Evidence without a GPU

| Check | Old rule | New rule |
|---|---|---|
| Exact fractions, vocab 2 and 3, 1 to 3 slots, 7 cutoffs (`cargo test -p memra-sampling spec_stop`) | off on 61 of 144 cases with a live cutoff | equal to the target on every case |
| (0.8, 0.2), cutoff 0.3 | 0.928 | 0.8 |
| 100k tokens per cell through the route's selector walk, lookup, admission and accept code (`cargo test -p memra-engine --lib admit::`), chi-square as a normal score | sampled rounds 79.0 to 142.7, sessions with lookup 32.5 to 80.5 at cutoffs above 0; at most 1.0 at cutoff 0 | at most 1.2 everywhere |

The last row covers DFlash2 (7 slots, cutoffs 0, 0.3, 0.6) and Tether (5 slots, cutoffs 0, 0.2, 0.3). The
old column is the same test file on 34686ca839, the commit that moves the old code unchanged into a host
module: three of six tests fail there, all six pass on 4a064f5db4. The two-token case gives 0.9281 there.
The toy target was chosen on the old rule's result alone. A first, flatter one could not see the fault at
cutoff 0.6: the cut always fired there, whatever was drawn.

`MEMRA_Q4E_SPEC_RS=0` (greedy draft, sample-match verify) passes before and after. Context lookup proposes
copied tokens without the cut, so those rounds were exact by reading; a session with lookup on was still
off, through the drafter rounds between them.

The skew has no fixed direction in surprisal. It favours the drafter's likely tokens, and at DFlash2 cutoff
0.6 the toy output became less likely under the target.

## Other places read for the same pattern

- Greedy rounds, plain decode, Qwen4 MTP drafts (argmax drafts, sample-match), Gemma and DeepSeek-V4
  drafts: no decision reads a drawn token without verify knowing.
- The general DFlash2 route sizes sampled windows on each row's maximum (`DFLASH2-SELECTOR-VT.md`): exact.
- The `qwen4exp_ids` probe's fixed-cost admission reads the whole draft. It now refuses sampled requests.

## Recorded numbers this touches

[AFFECTED.md](AFFECTED.md).

A nonzero cutoff does not always skew: one that no reachable product falls below, or that drops every later
slot whatever is drawn, leaves the law alone. That is the other 83 of the 144 small cases.

## Not covered by these tests

- The three call sites (`d2_step`, `tether_step`, the probe loop) are checked by reading. The test calls the
  same functions in the same order. The server measurement below runs the call sites themselves.
- Stop tokens inside a block, presence penalty, temperatures other than 1 and tails shorter than the depth:
  by derivation only.

## Open

- Not from this change: with a presence penalty the route ranks a fixed window of 32 candidates, in plain
  decode too. A request with `top_k` above 32 or unset is cut to 32, and at `top_k` 20 a token ranked below 32
  is missed once 13 of the top 32 carry the penalty.
  Where: `Q4eSampler::topk` in `crates/memra-engine/src/qwen4exp_gpu.rs` (lines 23022 to 23033) returns 32
  whenever the penalty is nonzero; `crates/memra-server/src/qwen4exp_serve.rs` line 974 sets the penalty. Not fixed.

- Speed and acceptance on the real server before and after, sampled and greedy, and a greedy bit-identity
  check.
- How far real sampled text moved: mean surprisal minus entropy of the emitted tokens, which is 0 for an
  exact sampler.
- The default cutoffs (Tether 0.2, DFlash2 0.3, 0.6 in the 4090 recipe) and `MEMRA_Q4E_SPEC_RS` on by
  default were chosen on the old sampler.
