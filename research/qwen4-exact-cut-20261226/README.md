# Qwen4 sampled drafts: the confidence cut skewed the output (2026-12-26)

Verdict: the Qwen4 server route's sampled drafts were not exact at the cutoffs it is served with. The cut removed a
drafted token because of the token that was drawn, and verify was not told. Fixed by telling it. The cut
keeps its rule and its draft lengths. On an RTX 5090 Laptop GPU the speed did not change within the measured
interval, greedy text is identical, and the skew seen in real text before the fix is gone after it.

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

## On the real server (2026-12-27)

One RTX 5090 Laptop GPU, `memra-server`, Qwen4-35B-A3B EXL3, 24,576-token context, one request at a time. 24
prompts (8 document tasks at 2K and 8K tokens, 4 each of chat, code, math and prose), up to 1,024 new tokens,
temperature 1.0, top_p 0.95, top_k 20. "Before" is 34686ca839 (the old cut, moved). "After" is the server built
from 4a064f5db4 plus 20eab73da2; the later commits do not touch the server's path. Arms ran in A B B A order
(Tether A B, B A) and waited up to 150 s for 60 C before each pass.

### Speed

Change per prompt: the mean over the seeds of log(after) minus log(before), then a Student t interval over the
prompts. A bootstrap over prompts gives these intervals to within 0.3 points ([raw/paired.txt](raw/paired.txt)).
The intervals cover the spread over prompts only, not seeds or heat.

| Drafter, cutoff | Prompts x seeds | Before | After | Change, 95% interval | Tokens per round |
|---|---:|---:|---:|---:|---:|
| DFlash2 fine-tuned, 0.6 | 24 x 3 | 140.6 tok/s | 140.6 | 0.0% [-1.6, +1.6] | +0.3% [-2.6, +3.2] |
| DFlash2 published, 0.3 | 24 x 3 | 142.8 | 141.4 | -1.0% [-2.3, +0.3] | -1.2% [-3.5, +1.2] |
| Tether, 0.2 | 16 x 3 | 124.6 | 125.2 | +0.5% [-0.9, +2.0], mostly clock | 0.0% [-1.7, +1.7] |

For Tether, read the tokens per round: 0.0% [-1.7, +1.7]. The card's clock explains most of the +0.5% in speed. In
two of the three seeds the fixed code ran first, at a higher mean clock, and in every seed the speed moved the way
the clock did:

| Seed | Speed | Mean clock, before and after | Clock | Tokens per round |
|---|---:|---:|---:|---:|
| 1 | -2.9% | 1755, 1715 MHz | -2.3% | -0.2% |
| 2 | +2.4% | 1663, 1705 | +2.5% | +0.8% |
| 3 | +2.1% | 1649, 1701 | +3.1% | -0.7% |

Scaled by the clock the change is about -0.6%. The clocks of the two DFlash2 comparisons agree to about 0.1%.

The seeds are equal in both arms but the texts are not: the two samplers use their random numbers differently.

Greedy text is identical before and after: 24 of 24 prompts for each DFlash2 drafter, 16 of 16 for Tether, and
the same text for all three drafters. Current main (dbecd40e61) and the moved old code give the same text on
24 of 24 prompts, greedy and sampled.

### Tether: the first plan measured plain decode

Plans 3a, 3b and 7 sent all 24 prompts to one server. Tether drafted 2 of them per server start and the other
22 ran without a drafter. No controller switched it off. With a drafter loaded the route has one conversation
slot and one side slot. A request that continues no conversation goes to the side slot when it has at most 8,192
prompt tokens and needs at most 16,384 positions, its token limit included, while the conversation slot holds
4,096 positions or more. That way it does not evict the conversation.
DFlash2 drafts on both slots, Tether only on the conversation slot (`Slot::side` in `qwen4exp_serve.rs`,
4603ca2c7a). The second prompt has 8,037 tokens and stayed in the conversation slot, so everything after it was
decoded plain. The rule reads only prompt lengths, so it is the same on every GPU.

So the 103.9 and 103.8 tok/s of those plans say nothing about the fix, nor does their cutoff comparison (0.1
against 0.2). `usage.spec` counts drafted rounds only, which is where "22 tokens per round" came from. Plans 9a
and 9b ran the 16 prompts below 4,096 tokens, which stay in the conversation slot: 96 of 96 sampled requests drafted. Those are
the numbers in the table. The same prompts ran at 101.7 tok/s without a drafter in plans 3a and 3b.

The timed greedy pass of plan 9a was 6.0% slower after the fix, with identical text and rounds. Its mean clock was 6.6%
lower (1620 against 1734 MHz), so it is a heat difference and not read as a speed result.

### Does real text follow the target

Traced runs at the served cutoffs, two seeds, about 47,000 tokens per DFlash2 arm, 2,300 for Tether. Each term is
centred on its mean under the target's own filtered row, so its sum over the standard deviation is a z score around 0
for an exact sampler.

| Drafter | Drafter's probability of the emitted token, minus its mean under the target (slots 1 and up) | | Surprisal minus entropy, z | |
|---|---:|---:|---:|---:|
| | Before | After | Before | After |
| DFlash2 fine-tuned, 0.6 | +0.0159 (z 6.0) | +0.0020 (z 0.8) | -2.9 | -2.1 |
| DFlash2 published, 0.3 | +0.0223 (z 10.4) | +0.0021 (z 1.0) | -4.2 | -0.7 |
| Tether, 0.2 | +0.0155 (z 1.6) | +0.0011 (z 0.1) | -0.9 | +0.8 |

The first statistic looks in the fault's own direction: the old code favoured tokens the drafter found likely, and
slot 0 was never cut. It was chosen after the runs, from the derivation above. The second was planned before
them and is weaker: for the fine-tuned drafter it does not tell before from after. The -2.1 left there is one of six
traces of the fixed code (the three above and three at cutoff 0); together they give chi-square 8.2 on 6 degrees
of freedom, p 0.22. Tether has too few drafted tokens here to show the fault or its absence; for Tether the
evidence is the exact enumeration and the 100k-token test.

### Cutoffs

| Change | Prompts x seeds | Speed, 95% interval |
|---|---:|---:|
| DFlash2 fine-tuned, 0.6 to 0.8 | 24 x 2 | +2.0% [-0.4, +4.4] |
| DFlash2 published, 0.3 to 0.55 | 24 x 2 | +1.0% [-1.8, +3.9] |
| `MEMRA_Q4E_SPEC_RS=0` to soft drafts, fine-tuned at 0.6 | 24 x 2 | +2.0% [+0.1, +4.1] |

Soft drafts against sample-match is inconclusive to slightly positive: the two seeds gave +4.0% and +0.1%, with the
clock 0.4% higher on the soft side.

For 0.6 to 0.8 the bootstrap interval is +0.3 to +4.6, so this card probably prefers the higher cutoff there. Two seeds
do not settle it.

Replaying the cutoff-0 traces with this card's round cost (7.6 ms plus 2.9 ms per verified row) predicts +1.4% for
the two cutoff changes, scored on the half that did not choose them. The best cutoff depends on that cost ratio, 2.6 here. On the RTX 4090 the recorded
rates at cutoff 0 and 0.3 (item 53 of the [4090 notes](../q4-ada-280-1218/README.md), one seed, old cut) put it
near 4: 185.1 and 264.0 tok/s at 2.77 and 2.46 tokens per round are 15.0 and 9.3 ms for 8 and about 3.5 rows, so 1.25 ms per row
on a base of 5 ms. The 2.77 comes from the traces here. A verified row is relatively cheaper there. At 4 the replay ([raw/ratio.txt](raw/ratio.txt)) puts
0.6 within 0.2% of the best cutoff and 0.3 within 0.4%, while 0.8 and 0.55 are 0.1% slower than the cutoffs in use. The defaults stay:
[decision](../../docs/decisions/QWEN4-SAMPLED-CUT.md).

The same replay compares cut rules, each at its best cutoff: the row maximum is 0.2% [-0.4, +0.1] behind the chosen rule for the
fine-tuned drafter and 0.8% [-1.1, -0.5] behind for the published one ([raw/choose.txt](raw/choose.txt)).

### Limits

- One laptop GPU. It was heat-throttled for 76 to 83% of every timed DFlash2 and first-plan Tether pass, equal in both arms,
  and for 44 to 67% in plans 9a and 9b, where the later pass of each plan ran at a lower clock.
  That favours the fixed code, which ran first in two of three seeds. Read the differences, not the speeds.
- 24 prompts, 24K context, one request at a time. Long contexts and agent turns were not measured.
- No RTX 4090 run. The recorded 4090 speeds are neither confirmed nor replaced.
- No presence penalty was set in any run.

### Files

`raw/` holds one JSON line per request (`plan*.jsonl`, generated text removed, its SHA-256 kept), clock and heat per pass (`plan*.gpu.jsonl`) and
the summaries. [raw/cpu-tests.txt](raw/cpu-tests.txt) is the output of the tests without a GPU, on the new code and on the old.

The traces (91 MB) are not in the repo; [raw/TRACES.sha256](raw/TRACES.sha256) names them. `raw/tokens.csv.gz` and
`raw/slots.csv.gz` (4.8 MB together, written by [tools/compact.py](tools/compact.py)) keep what the z scores and the replays
need, per token and per drafted slot. [tools/recompute.py](tools/recompute.py) computes `exactness.txt`, `choose.txt`,
`ratio.txt` and the chi-square from them and checks every line. It cannot check the tables against the traces.

`tools/` holds the scripts and plans.
SUMMARY.txt was written before plans 9a and 9b, and its Tether rows are the plain-decode ones.

## Open

- An RTX 4090 run of the fixed code: speeds per domain and the cutoffs.
- Tether on the side slot. A server that alternates a long conversation with small requests decodes those small
  requests without Tether. That is how the slot was built; nothing here measures what drafting there would cost in memory.
- Not from this change: with a presence penalty the route ranks a fixed window of 32 candidates, in plain
  decode too. A request with `top_k` above 32 or unset is cut to 32, and at `top_k` 20 a token ranked below 32
  is missed once 13 of the top 32 carry the penalty.
  Where: `Q4eSampler::topk` in `crates/memra-engine/src/qwen4exp_gpu.rs` (lines 23022 to 23033) returns 32
  whenever the penalty is nonzero; `crates/memra-server/src/qwen4exp_serve.rs` line 974 sets the penalty. Not fixed.
