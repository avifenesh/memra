# Tether v4 on Qwen4 EXL3

The single-GPU greedy probe accepts the [pinned Tether v4 export](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether/tree/c394ae253056d411d9d504c40720f21747ad2074)
with either [EXL3 target](README.md#artifacts). Build `qwen4exp_ids` and
`tether_parity` from `memra-engine` for the GPU in use.

```sh
export MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0
qwen4exp_ids "$TARGET" 3 128 --tether "$DRAFT" < requests.jsonl
```

Each JSON line has `name`, `kind`, `ids` (prompt token IDs) and `limit`
(new-token budget). Every request starts with fresh state. Depth 3 means
three proposals and four target rows. Tether supports 1–8 proposals. Its
first slot predicts the successor of the known bonus token, whereas
[DFlash2](DRAFT.md) uses row zero for the bonus itself.

## Experimental HTTP route

Use the same target and draft directories as the probe. The server accepts
one active session and defaults to two proposals per round.

```sh
MEMRA_MODELS="qwen4=$TARGET" MEMRA_ADDR=127.0.0.1:19453 MEMRA_COMPAT=openai \
MEMRA_Q4E_SESSIONS=1 MEMRA_Q4E_PREFILL_CHUNK=128 \
MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0 \
MEMRA_Q4E_TETHER="$DRAFT" MEMRA_Q4E_TETHER_DEPTH=2 memra-server
```

Set `temperature` to zero for greedy verification. A sampled request or
a single remaining token uses plain decoding. The server emits verified
tokens individually so a stop can end the response inside a block.
`usage.spec` appears only when verification ran. It records rounds,
drafted tokens, accepted tokens and the acceptance rate. For streaming,
request `stream_options.include_usage`. Cached prompts must leave at
least one suffix token to refresh the residual ring.

The [HTTP regression](tools/ada_tether_http.py) starts its own loopback
servers for plain decoding and depths 2 and 8. It checks streaming and
buffered completions, stop IDs and strings, sampled fallback, cache
isolation, disconnect recovery and one-token cache extensions.

```sh
python research/modelplan-onboarding-qwen4-exl3-20261215/tools/ada_tether_http.py \
  "$SERVER" "$TARGET" "$DRAFT" warmed/speed.jsonl edges-v2/test.jsonl "$NEW_OUT"
```

## State and memory

The last committed input at position `p` supplies the four-stream residual.
Its target prediction supplies the bonus embedding. The bonus PLE lookup
uses the last two committed inputs, with EOS padding and segment resets.
Queries start at `p`. Each cross-attention layer reads the first 16 and
latest 1,008 target KV rows through `p`, with no duplicates. Recurrent
reads map adjacent value heads `2g, 2g+1` to native heads `g, g+16`.

The target verifies the bonus and proposals in one pass. A mismatch
retains the bonus and matching proposal inputs, then rolls back recurrent
state and convolution histories. The mismatch prediction becomes the next
bonus. No draft KV cache is allocated. The five pairs of target layers
are `(10,11)`, `(18,19)`, `(26,27)`, `(34,35)` and `(38,39)`, recurrent first.

The 143 tensors include 393,019,392 BF16 projection parameters, 270,368
parameters expanded to F32, and two BF16 selector tables on the host.
With two normalization vectors the device allocation is 787,128,960 bytes,
excluding workspaces and target storage. The host tables use 254,279,680
bytes. The probe uses the target's full packed head with generation padding
masked. It does not load MTP alongside Tether.

The ID probe checks the loaded MTP block against the selected drafter
and reports `mtp_loaded` in the configuration line. On the HTTP route,
check the `[q4e-serve] drafter=... mtp_loaded=false` startup line. The
server also prints a global speculative policy table; that table is not
a list of loaded tensors. For live device bytes, subtract the `used`
field of `target_pool_bytes` from `loaded_pool_bytes` in a Tether run.
The MTP control loads its block with the target, before the first sample.

## Experimental draft admission

The ID probe accepts per-request JSON fields. Omit them for fixed depth.

* `adaptive: true` sets the next parallel draft depth to the preceding
  accepted count plus one, capped at the requested depth.
* `cutoff` in `[0,1]` limits verification to a prefix using cumulative
  confidence. At least one proposal is retained. The block drafter still
  computed every slot in `block_widths[i][0]`; only `block_widths[i][1]`
  proposals go into the verifier, alongside the bonus.
* For Tether, positive `fixed_cost` replaces the cutoff. It maximizes
  `(1 + sum of cumulative slot probabilities) / (fixed_cost + depth)`,
  breaking ties toward shorter blocks, with a minimum of two proposals
  when available. The probabilities come from a softmax over the 16
  candidates; they are not calibrated acceptance rates.
  Since 2026-12-26 a sampled request with soft drafts refuses `fixed_cost`:
  the length would depend on every drawn token.
* `inspect: true` follows plain greedy decoding and records the Tether
  candidates, chosen path and confidence at every nonterminal anchor.
  The [inspection runner](tools/ada_tether_inspect.py) reconstructs
  block boundaries and accepted prefixes from this independent trajectory.

The [admission runner](tools/ada_admission.py) reverses the order of
policies on the second pass. `verify_ms` ends after target readback;
`rewind_ms` measures host dispatch, not synchronized GPU time. `chain_ms`
and `replay_ms` distinguish proposals from catch-up. Compare proposal
depths on the same binary and report actual emitted tokens separately
from `1 + accepted / rounds` when the budget truncates the last round.

## Reproduction

The portable PyTorch check needs only the public config and weights.
The exporter verifies both hashes. An optional third argument names a
directory containing the original training module `qwen4_tether.py`;
that file is hash-checked and is not part of the Hugging Face export.
Run from the repository root with fresh output directories:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 python tools/tether_oracle.py "$DRAFT" oracle
tether_parity "$DRAFT" oracle
tether_parity "$DRAFT" --capture "$TARGET" capture
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 python tools/tether_oracle.py "$DRAFT" replay --capture capture
```

The [synthetic reference](tether/synthetic.json) uses 1,067 positions and
eight slots. Each prefix must reproduce the selector path exactly. The
maximum absolute error divided by the reference absolute maximum must be
at most `1e-5` separately for each layer, normalized selector input and
pre-head state. The [RTX 5090 Laptop check](tether/sm120a.log) reached
`1.77e-6` or less across all widths against the training implementation.
The [portable check](tether/portable-sm120a.log) reached `1.65e-6` or less.

The second check wraps a 256-row residual ring, verifies nine inputs,
keeps two ending in EOS and discards seven. PyTorch reads the dequantized
target KV, undoes native recurrent head ordering, checks the bonus PLE
indices, and recomputes all five layers. For the selector it uses the
captured target logits. All eight proposals matched on both
[published](tether/published.json) and [candidate](tether/quality-443.json)
targets. Worst feature errors were `5.08e-7` and `6.52e-7` respectively.
Those numbers use the training implementation. The portable version
matched its paths on all three fixtures. Its worst errors against CUDA
were `5.55e-7` on [published](tether/published-portable.json) and
`5.74e-7` on [candidate](tether/quality-443-portable.json) inputs.
This comparison tests the drafter on target state. It does not independently
qualify the target, packed head or serving path.

On the published checkpoint, [13 boundary cases](tether/boundary.json)
covered budgets 1–12 and 23, one-token prompts, EOS resets and lengths
around 16, 128 and 1,024 tokens. Both depth 3 and depth 8 matched plain
tokens and stop offsets with Q8 KV/index and again with F32 KV/index.
The BF16 trunk was common to both cache settings. The [DFlash2 control](tether/d2-test-k3.jsonl)
matched the same [Q8 plain run](tether/q8-test-k0.jsonl). Rebuild the
input from the evaluation kit with `python scripts/ada_edges.py short --tether`.
`short/test.jsonl` has SHA-256 `20c7a1f9152ac2df26fa9281d425931a98a84659aab50c64b67c5caaad06fc68`.

`tether_parity --rollback "$TARGET"` measures the target's live CUDA
pool allocation before and after arming rollback, with 1,100 positions
and a 256-row residual ring. It synchronizes the stream at both readings.
`qwen4exp_ids` separately records live and reserved pool bytes and their
high-water marks for load and each fresh request. These are pool metrics;
`free_bytes` is a board-wide sample taken after generation.
The [RTX 5090 Laptop measurements](tether/rollback/measure.jsonl) matched
the [drinkme model](https://github.com/avifenesh/drinkme/blob/e5099b7/src/drinkme/doors.py)
at every width from 2 through 9: `11,632,640 + width × 63,930,372`
bytes per sequence. The [load delta](tether/rollback/test-k2.jsonl)
was exactly 787,128,960 bytes. Each speculative row reports `plain_steps`
and an `accept_hist` whose bin `i` counts rounds accepting `i` proposals,
excluding the known bonus. The bin counts sum to `rounds` and their
index-weighted sum equals `accepted`.

### Prefix-only rollback

The verifier now saves the states after columns 1 through `width - 1`.
Full acceptance uses the live state. The public multi-step scan still
writes all requested snapshots. On an RTX PRO 6000 Blackwell Max-Q
workstation, [live allocations](tether/prefix/measure.jsonl) dropped by
`30 × 32 × 128 × 128 × 4 = 62,914,560` bytes per sequence at widths 2–9.
At width nine this takes rollback from 587,005,988 to 524,091,428 bytes.
The high-water mark for live pool bytes fell by the same amount on all
13 short requests, relative to the [full-snapshot control](tether/prefix/controls/test-k8.jsonl).

The [replay](tools/ada_rewind.sh) tests every keep count and follows the
final full accept with another round. Both the [multi-column scan](tether/prefix/replay/rewind-bit-replay-mt1.tsv)
and the [per-token fallback](tether/prefix/replay/rewind-bit-replay-mt0.tsv)
matched all 166 committed vocabulary rows bit for bit over 45 rounds.
Depth-eight tokens, stops and proposal counts also matched with
[`gdnmt=1`](tether/prefix/k8-mt1.jsonl) and [`gdnmt=0`](tether/prefix/k8-mt0.jsonl).
The [audit](tools/ada_prefix_audit.sh) runs the [synthetic oracle](tether/prefix/gate.tsv)
with F32 cache settings. Forcing the checkpoint's Q8 settings into that
oracle fails one row on both binaries with either TF32 setting tested;
all [paired receipt lines](tether/prefix/crossover.json) after the binary
header matched. The real replay uses Q8 caches and default arithmetic.

### Top-16 selector

The warp merge and paired score readback cut draft time by 27–29% per
round on the RTX PRO 6000 Blackwell Max-Q workstation. Each row below
compares three interleaved pairs against the original eight-slot build,
before the wide verifier and prefix changes. Rates are median decode
tokens/s. Gains are medians of paired ratios.

| Target | Depth | Original | Warp | Decode gain | Wall gain |
|---|---:|---:|---:|---:|---:|
| [Published](tether/selector/published/ab-k2/audit.json) | 2 | 177.63 | 186.53 | 5.02% | 4.30% |
| [Published](tether/selector/published/ab-k3/audit.json) | 3 | 176.79 | 184.24 | 4.14% | 3.66% |
| [Candidate](tether/selector/quality-443/ab-k2/audit.json) | 2 | 178.38 | 187.69 | 4.67% | 4.03% |
| [Candidate](tether/selector/quality-443/ab-k3/audit.json) | 3 | 178.58 | 185.65 | 4.13% | 3.52% |

All 24 runs matched their plain reference on 26 requests. Within each
depth the accepted, drafted and round counts matched per request.
The [validator](tools/ada_validate_pairs.py) recomputes rates from the
16 timed requests. These runs predate TF32 logging. The 18 boundary
cases matched plain at depths 2, 3 and 8 on each target. The original
campaign fixture covered seven slots; the [separate eight-slot check](tether/selector/selector-v1-120a-training8.log)
matched all selector paths. The [workstation](tether/selector/topk-wrx.tsv)
and [laptop](tether/selector/topk-120a.tsv) kernel probes matched scores
and indices bit for bit at widths 1–8.

The [pool measurements](tether/rollback/) used `NVIDIA_TF32_OVERRIDE=0`
for the entire process, including target prefill. Keep this setting the
same on both sides of a token comparison. New raw configs record
`tf32_override` (`null` means unset); older configs lack that field.
The [depth 2](tether/rollback/test-k2.jsonl), [3](tether/rollback/test-k3.jsonl),
[4](tether/rollback/test-k4.jsonl) and [8](tether/rollback/test-k8.jsonl)
runs matched the [TF32-disabled plain control](tether/tf32/rollback-120a-0.jsonl)
on all 13 short-budget requests, including stop offsets and processed counts.
In a [two-build control](tether/tf32/program.sha256) on the RTX 5090 Laptop,
the earlier and integrated binaries produced identical plain results at
each setting. Only 7/13 matched between settings. The first differing
output was already the first token for prompt lengths 1,024, 1,025 and
1,067. The effect therefore precedes any draft verification. Compare
the [default run](tether/tf32/rollback-120a-default.jsonl) with the
disabled run above. Here `default` means the variable was unset.

The [campaign](tools/ada_tether.sh) checks continuations and stop offsets
against plain generation, times the warmed suite at multiple depths and
compares the same binary's MTP2 control. Run it under the GPU lease with
the input kits described in the [main report](README.md). The
[checksums](tether.sha256) cover the reference summaries, build digests,
and manifests for regenerating the raw arrays.

## RTX 4090 results

The [December 16 follow-up](ADA.md) compares confidence admission, page
prefetch, draft and target graphs, and two verifier fusions with paired
controls. It includes a CPU replay of the raw measurements.

### What limits Tether on the historical prompts?

On the published target, MTP emitted more tokens per round in all six
domains of the [historical suite](tether/historical-tether-suite.json).
The difference persists at identical prefixes. Of 1,554 positions where
both depth-three runs started a round with room for all proposals and
a bonus, Tether won 153 and lost 360 by accepted prefix length. At depth
two the counts were 158 wins and 339 losses at 1,735 shared positions.
These are matched positions, not independent statistical trials.

One warmed process per arm, ten warmups and 14 timed requests (6,016
generated tokens per arm). The [inputs](tether/ada-cross/inputs.jsonl)
use the reasoning-off template, including the same history for every
turn. All four arms matched [plain](tether/ada-cross/plain.jsonl) on all
24 requests. Same [binary and target](tether/ada-cross/program.sha256),
BF16 trunk, Q8 KV/index, chunk 128, eager execution and unset TF32
override. Decode and wall columns are geometric means of request rates.
Yield is the arithmetic mean of actual emitted tokens per speculative
round per request, excluding the first token and plain tails.

| Draft | Decode tok/s | Wall tok/s | Yield | Rounds | Draft ms/round |
|---|---:|---:|---:|---:|---:|
| [Tether 2](tether/ada-cross/tether2.jsonl) | 117.11 | 110.21 | 2.2010 | 2,778 | 4.809 |
| [MTP2](tether/ada-cross/mtp2.jsonl) | 135.60 | 126.15 | 2.3285 | 2,622 | 1.625 |
| [Tether 3](tether/ada-cross/tether3.jsonl) | 113.50 | 106.93 | 2.5152 | 2,485 | 5.350 |
| [MTP3](tether/ada-cross/mtp3.jsonl) | 130.63 | 121.70 | 2.7351 | 2,279 | 2.414 |

Draft time is total time excluding draft prefill divided by total rounds.
MTP2 omitted seven final bonuses and MTP3 omitted six. The [report](tether/ada-cross/report.txt)
reconstructs these cases from the boundaries and checks acceptance
histograms and device residency. The two drafters ran separately. This
replays prompts and budgets, not another engine's cache, precision or
counter semantics. Cross-engine acceptance comparisons need original
drafted, accepted and emitted counts.

### Paying for fewer verification rows

The [depth-four experiment](tether/ada-inspect/report.txt) kept the draft
block and chose the length of the prefix to verify. The `fixed_cost=4.5`
policy verified 36% fewer proposals, gave up 36 accepted tokens and took
36 extra rounds. Verification fell from 13.74 to 11.67 ms per round.
Drafting stayed near 2.32 ms. This is a verification saving; the draft
and target still run in separate stages.

| Policy | Computed | Verified | Accepted | Decode tok/s | Wall tok/s |
|---|---:|---:|---:|---:|---:|
| Fixed depth 4 | 5,222 | 5,222 | 1,730 | 147.89 | 140.11 |
| Cost 4.5 | 5,370 | 3,326 | 1,694 | 163.87 | 154.38 |
| Cost 9 | 5,282 | 3,586 | 1,716 | 162.48 | 153.17 |

One [warmed interleaved sweep](tether/ada-inspect/rates.jsonl) on the
published target, two warmups, eight primes and 16 timed requests per
policy. The second pass reversed the prompt and policy order. Every
continuation and stop matched plain. Geometric mean paired decode gain
for cost 4.5 was 10.80% (95% interval 7.68–13.93%); wall gain was 10.19%
(7.17–13.20%). The [checker](tools/ada_selector_report.py) averages the
two log ratios per prompt and resamples eight prompts 20,000 times. These
intervals describe prompt variation within one sweep. Independent
repetitions and thermal controls are still needed for a default.

The [plain-path trace](tether/ada-inspect/inspect.jsonl) contains 1,528
first-slot predictions. The correct ID appeared in 1,420 top-16 sets.
The unary winner hit 1,082 times; the selected path hit 1,071 (30 rescues,
41 losses). Later slots change that tradeoff: replaying the actual walk
at depth four took 659 rounds versus 661 in a unary simulation. The
checker reproduced every observed depth 2/3/4 boundary across
1,506/1,386/1,318 timed rounds. The candidate sets alone do not explain
the gap to MTP.

```sh
python tools/ada_cross_report.py tether/ada-cross tether/historical-tether-suite.json
python tools/ada_selector_report.py tether/ada-inspect tether/ada-integrated/published/speed
```

### Draft handoff and rewind

The [Tether](tether/ada-trace/tether3.trace.txt) and
[MTP](tether/ada-trace/mtp3.trace.txt) Nsight captures each cover one
64-token request after a warmup. Their 24 full four-row verification spans
averaged 12.66 and 12.73 ms respectively. Tether's 2.08 ms draft span
included 0.970 ms of dense kernels, 0.578 ms of packed head kernels and
0.032 ms of top-k kernels. The median gap from the last draft kernel
to the first target kernel was 79 µs, including transfers and host work.
Eliminating that gap alone would recover less than 1% of a typical round.

Between consecutive full-width verification blocks, each rejection
restored 30 recurrent states of 2 MiB each. The mean summed device copy
duration was 139 µs per rejected block in both captures. Full acceptance
needed no such copies. The [parser](tools/ada_spec_trace.py) checks this
against the actual commit boundaries: 17 rejected and six full for
Tether, 15 rejected and eight full for MTP. These are profiled spans,
not uninstrumented throughput. The [source hashes](tether/ada-trace/sources.sha256)
identify the raw profiles. Given an exported SQLite trace, run
`python tools/ada_spec_trace.py TRACE.sqlite tether/ada-trace/tether3.jsonl`
or use the matching `mtp3.jsonl`.

### Integrated verifier, selector and prefix rollback

One warmed sweep per arm at [ad3875f10e](https://github.com/avifenesh/memra/commit/ad3875f10ec33cfc98835a4500771efcd260813c)
on a single RTX 4090, driver 620.70.06. The [binary hashes](tether/ada-integrated/integrated-v1-89.sha256)
identify the ID probe and HTTP server. Each arm ran two warmups, eight
primes and 16 timed fresh requests (eight prompts in both orders, 192
tokens each). Rates are geometric means in tokens/s. Decode excludes
time to first token; wall includes prefill but excludes model loading,
state allocation and tokenization. Same BF16 trunk, Q8 KV and index,
chunk 128, eager target and unset TF32 override across the sweep.

| Target | Plain decode | Tether 2 | Tether 3 | Tether 8 | MTP2 | Best Tether wall | MTP2 wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Published](tether/ada-integrated/published/matched.tsv) | 113.57 | 155.04 | 153.94 | 118.96 | 170.11 | 146.65 | 159.79 |
| [Candidate](tether/ada-integrated/candidate/matched.tsv) | 111.93 | 156.68 | 157.13 | 121.95 | 169.50 | 148.39 | 159.23 |

On the published target, Tether 2 needed 1,506 rounds versus 1,424 for
MTP2. Drafting took 2.057 versus 1.642 ms/round excluding draft prefill.
On the candidate the same comparison was 1,472 versus 1,396 rounds and
2.120 versus 1.832 ms/round. Tether still spent more time drafting and
accepted fewer proposals. This build predates separate rewind timing.
The earlier eight-slot run below was separate, not an interleaved A/B.

In the original `acceptance.tsv` files the column labeled
`emitted_per_round` is `1 + accepted / rounds`. A budget can end on an
accepted MTP proposal without emitting the bonus. Counting actual output
after the first token and excluding plain tails gives 2.1461 (MTP2) and
2.0239 (Tether 2) on published, 2.1891 and 2.0707 on candidate. The
checker reconstructs these values from the round boundaries.

The published plain and Tether probes both started with 20,291,052,168
live device bytes; the candidate started with 22,230,131,336. Tether
added exactly 787,128,960 bytes on either target. The separate MTP2
controls started 723,920,896 bytes above plain. These are pool allocations
before requests, not board usage or peak memory.

The [checker](tools/ada_integrated_check.py) compares every arm against
plain and the earlier build. Tokens, stops and speculative round boundaries
matched on both targets, including all 18 boundary cases and the two long
retrievals. The [rollback check](tether/ada-integrated/rollback.log)
covered verifier widths 2 through 9. Both recurrent paths replayed
[166 full-vocabulary rows](tether/ada-integrated/replay.log) bitwise.
The [published](tether/ada-integrated/http-published/) and
[candidate](tether/ada-integrated/http-candidate/) HTTP runs each matched
30 plain cases at depths 2 and 8, with 27 speculative responses per depth.
These experimental checks do not qualify general serving.

```sh
python tools/ada_integrated_check.py tether/ada-integrated tether/ada-v2
```

### Original eight-slot build

On a single 24 GB RTX 4090, the eight-slot build reached about 145–147
tokens/s at depths two and three. MTP2 was faster on both checkpoints.
These are warmed geometric means over 16 requests of 192 tokens each,
with BF16 trunk, Q8 KV and index, and chunk 128. The build predates the
wide verifier, warp selector, prefix rollback and TF32 telemetry.

| Target | Plain decode | Tether 2 | Tether 3 | Tether 8 | MTP2 | Best Tether wall | MTP2 wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Published](tether/ada-v2/published/matched.tsv) | 113.37 | 144.97 | 144.98 | 90.39 | 165.96 | 137.63 | 156.14 |
| [Candidate](tether/ada-v2/candidate/matched.tsv) | 112.26 | 147.43 | 147.41 | 87.52 | 165.15 | 139.83 | 155.39 |

The [eight-slot oracle](tether/ada-v2/published/parity.log) matched the
selector at every width. Every measured depth matched all 26 plain
continuations and stops, including eight repeated prompts. Depths 1, 3
and 8 matched plain on all 18 boundary requests per target. Depth 3
recovered the code at both 3,049 and 14,549 tokens on each target.

Compare at the same depth: two proposals normally verify three target
rows. The original Tether timer includes rollback dispatch; MTP's stops
after target readback. The small verification gap does not isolate a
kernel difference. Draft time below excludes draft prefill and includes
MTP catch-up. Each time is a total divided by the timed round count.

| Target | Draft | Draft ms/round | Verify ms/round | Accepted / proposed | Rounds |
|---|---|---:|---:|---:|---:|
| [Published](tether/ada-v2/published/acceptance.tsv) | MTP2 | 1.64 | 11.40 | 1640 / 2848 | 1424 |
| Published | Tether 2 | 2.61 | 11.55 | 1542 / 3006 | 1506 |
| [Candidate](tether/ada-v2/candidate/acceptance.tsv) | MTP2 | 1.84 | 11.47 | 1670 / 2792 | 1396 |
| Candidate | Tether 2 | 2.67 | 11.54 | 1576 / 2932 | 1472 |

### Isolated RTX 4090 kernels

The [top-16 probe](tether/ada-probes/topk-89.tsv) compared the original
sharded selection with a warp merge. At three proposal rows it fell from
583.00 to 33.45 microseconds. IDs and scores matched at all eight widths,
including ties and vocabulary padding. This measures GPU candidate
selection only, before host transfer and the trilinear walk.

The [split dense kernel](tether/ada-probes/split-89.tsv) improved all 40
width 5–9 cases by 1.07–1.55×. The geometric mean ratio at widths 2–4 was
0.9994. [Sharing head reads](tether/ada-probes/head-89.log) at widths 5–9
gave 2.74–3.06× for six-bit and 3.27–3.81× for eight-bit weights relative
to independent reads. All outputs matched bitwise. The separate
[load pipeline experiment](tether/ada-probes/head-ilp-89.tsv) showed no
consistent improvement at hidden size 2,048. These isolated ratios do not
predict end-to-end throughput or change the eight-slot results above.

## Workstation results

One process per arm on an RTX PRO 6000 Blackwell Max-Q, BF16 trunk,
Q8 KV and index, chunk 128. The first build supported seven proposal
slots. Each process ran two warmups and primed eight prompts, then
generated 192 tokens per prompt in forward and reverse order. The table
shows geometric means over the 16 timed requests. All Tether depths
(2, 3, 4, 5, 7) and MTP2 reproduced all 26 plain continuations and
stop offsets on each checkpoint.

| Target | Plain decode | Tether 2 | Tether 3 | MTP2 | Best Tether wall | MTP2 wall |
|---|---:|---:|---:|---:|---:|---:|
| [Published](receipts/tether-workstation/v1/published/matched.tsv) | 141.85 | 177.95 | 177.04 | 203.34 | 167.11 | 187.98 |
| [Candidate](receipts/tether-workstation/v1/quality-443/matched.tsv) | 142.17 | 180.04 | 178.30 | 200.02 | 168.89 | 185.09 |

All rates are tokens/s. Tether 3 used fewer verification rounds than MTP2
on both targets, but each round cost more. On [published](receipts/tether-workstation/v1/published/acceptance.tsv)
it took 1,368 rounds versus 1,390, with 3.37 versus 2.06 seconds drafting
and 14.24 versus 13.01 seconds verifying. The [candidate](receipts/tether-workstation/v1/quality-443/acceptance.tsv)
took 1,350 versus 1,412 rounds. Tether 3 reproduced all four plain
retrieval-suite continuations per model. Both returned the code at 3,049
and 14,549 tokens, but only the candidate's longer answer matched the
requested format exactly.

The [eight-slot build](receipts/tether-workstation/v2/parity.log) matched
plain on 18 boundary cases at depths 3 and 8 on [published](receipts/tether-workstation/v2/published/)
and [candidate](receipts/tether-workstation/v2/quality-443/). Depth 3 also
reproduced the first build's per-request acceptance counts. The [DFlash2
control](receipts/tether-workstation/v2/d2-control/test-k3.jsonl) matched
the published target's plain answers.

### Wide verification on the published checkpoint

At depth four the verifier reads five rows. Sharing BF16 matrix and packed
head reads across rows 5–9 reduced the [median verification time](tether/wide/k4-audit.json)
from 15.60 to 11.92 ms per round. Draft time stayed at 2.66 versus
2.65 ms. In [three interleaved pairs](tether/wide/ab/summary.json) on the
same workstation, median decode went from 133.51 to 167.28 tokens/s
(median paired ratio 1.252). Wall throughput went from 126.91 to 156.91
(1.235). All six runs matched plain on 26 requests. They accepted 1,754
of 5,140 proposals across 1,294 rounds on the 16 timed requests, with
identical per-request counts. These builds predate TF32 telemetry.

The [depth sweep](tether/wide/matched.tsv) still favored depth two at
178.30 tokens/s, behind MTP2 at 204.12. Depth eight reached 120.36,
below plain at 141.86. More accepted proposals did not offset the cost
of verifying nine rows. The paired result isolates the wider kernels;
it excludes the separate warp selector and prefix snapshot experiments.

The RTX 5090 Laptop matched the original [eight-slot reference](tether/wide/training8.log)
and passed the [dense](tether/wide/split-120a.tsv) and [head](tether/wide/head-120a.log)
bit checks. Run [the campaign](tools/ada_tether_wide.sh) with the
eight-slot fixture, then check the raw timings with
`python tools/ada_validate_pairs.py OUT/ab OUT/speed/speed-k0.jsonl warmed/speed.jsonl WIDE_SHA BASE_SHA --depth 4`.
