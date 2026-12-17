# Qwen4-35B-A3B EXL3: native text bring-up, 2026-12-15

The higher-rate candidate reduced BF16-reference KL in both engines. It did
not establish a task accuracy win. The published build ran on a physical
RTX 4090 in Memra and ExLlamaV3. NInfer-4090 with its own low-RAM weights
led this initial short-prompt sweep.

The [December 16 follow-up](ADA.md) compares Tether and MTP on the same
prompts, tests three changes to the verifier and covers QEngine's separate
checkpoint. It includes a CPU replay of the measurements.

## Artifacts

| Label | Routed average | Head | SHA-256 of `MANIFEST.sha256` |
|---|---:|---:|---|
| [Published](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB/tree/0f66aed15f29b6cba390ec5a219482f2245baba8) | 3.9833 | 6 | `4e8f6e748ae644b773321b11501eb954c24095cdac506a6bba83fc08dbaf4571` |
| `quality-443`, experimental | 4.4333 | 8 | `ad610adc0a86c6988079cc009ac8564fbcac23b08a0a49d5d7ae9ef0d0c3e6e1` |

Both [published](receipts/lock-published/artifact.lock) and
[candidate](receipts/lock-quality-443/artifact.lock) bind 128,805 tensors to
the same plan. The physical shard list includes the n-gram table outside the
main weight map. Its 20,800,491,544 bytes are host-mapped; measure page faults
and available host memory separately from device allocations.

The single-GPU runner supports two external drafters:
[Tether v4](TETHER.md) reads live target state, while
[causal DFlash2](DRAFT.md) builds a separate cache from five target reads.
Both use the same target verifier and rewind after a rejection.

## Fidelity

One deterministic pass per cell on an RTX PRO 6000 Blackwell Max-Q.
The 36 source chunks contribute eight nested
prefixes each (24 wiki chunks, 12 code chunks). Preserve all 248,320 head
rows when normalizing, including 243 outside the tokenizer. Score BF16's
retained support plus one residual probability bucket. Lower KL is better.
The input hashes are in [inputs.sha256](inputs.sha256); evaluation content
and full logit dumps stay out of this tree.

| Executor | Published KL | Candidate KL | Published top-1 | Candidate top-1 |
|---|---:|---:|---:|---:|
| Memra, reconstructed F32, Q8 KV and index | [0.033147](receipts/pub-native-v1.jsonl) | [0.020231](receipts/quality-443-native-v1.jsonl) | 270/288 | 271/288 |
| Memra, BF16 trunk, Q8 KV and index | [0.031908](receipts/published-native-bf16-panel.jsonl) | [0.020838](receipts/quality-443-native-bf16-panel.jsonl) | 271/288 | 271/288 |
| ExLlamaV3 1.7.4, 16-bit cache | [0.028660](receipts/published-panel-v2.jsonl) | [0.018571](receipts/quality-443-panel-v2.jsonl) | 268/288 | 275/288 |

Resampling paired chunks within each domain (10,000 draws, seed 4090)
puts the [native](receipts/native-panel-comparison.txt) KL difference at
−0.012916, 95% percentile interval [−0.023606, −0.004239]. The top-1
interval includes zero. The [oracle](receipts/oracle-panel-comparison.txt)
also favors the candidate on KL. The cache and arithmetic differ across
engines, so these rows do not isolate the cost of either difference.

```sh
python3 tools/ada_quality.py --panel receipts/pub-native-v1.jsonl receipts/quality-443-native-v1.jsonl
python3 tools/ada_quality.py --panel receipts/published-panel-v2.jsonl receipts/quality-443-panel-v2.jsonl
```

The [BF16 trunk comparison](receipts/bf16-panel-comparison.txt) gives a
paired KL difference of −0.011070 [−0.019753, −0.003330]. Changing the
candidate's [trunk from F32 to BF16](receipts/candidate-trunk-comparison.txt)
gave +0.000607 [−0.003074, +0.004822].

| Executor | Published choices | Candidate choices | Published math | Candidate math |
|---|---:|---:|---:|---:|
| Memra BF16 | [75/120](receipts/published-native-bf16-choice.jsonl) | [71/120](receipts/quality-443-native-bf16-choice.jsonl) | [39/40](receipts/longmath-memra-published/math-k0.decoded.jsonl) | [39/40](receipts/longmath-memra-quality-443/math-k0.decoded.jsonl) |
| ExLlamaV3 | [72/120](receipts/published-choice.jsonl) | [73/120](receipts/quality-443-choice.jsonl) | [40/40](receipts/longmath-exl-published/math-k0.jsonl) | [39/40](receipts/longmath-exl-quality-443/math-k0.jsonl) |

Choices use the highest next-token logit among the allowed letters. Math
uses the final answer with a 1,024-token budget, 20 English and 20 Hebrew
questions. At 256 tokens some answers were cut off. The remaining native
miss on each checkpoint was Hebrew question 99, which ended naturally.

## RTX 4090

One stream, greedy, official reasoning-off IDs. After two warmups and an
untimed pass over the eight prompts, each engine generated 192 tokens for
each prompt in forward and reverse order. Each request starts fresh. Input
hashes and lengths match across engines. All eight texts repeated within
each arm. This measures warm mapped-file access, not cold start or prefix
cache reuse. See [input hashes](warm-inputs.sha256) and [raw timings](receipts/ada/warm.tsv).

| Engine and weights | Depth | Decode tok/s | Wall tok/s | First token ms |
|---|---:|---:|---:|---:|
| Memra BF16 trunk, published | 0 eager | 113.4 | 109.1 | 75.3 |
| Memra BF16 trunk, published | 0 graph | 119.6 | 114.7 | 75.7 |
| Memra BF16 trunk, published | 2 | 159.9 | 147.7 | 104.3 |
| ExLlamaV3 1.7.4, published | 0 | 165.9 | 157.3 | 75.3 |
| ExLlamaV3 1.7.4, published | 2 | 232.5 | 217.8 | 68.8 |
| ExLlamaV3 1.7.4, published, Q8 cache | 0 | 178.0 | 170.6 | 58.1 |
| ExLlamaV3 1.7.4, published, Q8 cache | 2 | 231.7 | 218.2 | 65.0 |
| NInfer-4090, low-RAM | 0 | 272.6 | 263.5 | 27.8 |
| NInfer-4090, low-RAM | 3 | 274.1 | 263.7 | 30.3 |
| llama.cpp, NVFP4 Q6K + Q8_0 n-grams | plain | 152.8 | 147.3 | 53.1 |
| llama.cpp, NVFP4 Q6K + Q8_0 n-grams | MTP | 172.6 | 164.8 | 58.4 |
| Memra NVFP4 + Flare n-grams, repaired | 0 eager | 111.3 | 106.9 | 79.3 |
| Memra NVFP4 + Flare n-grams, repaired | 2 | 137.8 | 130.0 | 88.6 |

Geometric means over 16 requests per arm, one run per cell. Decode uses
191 tokens after the first, wall uses all 192. The engines expose different
timing boundaries: Memra starts after state allocation, ExLlamaV3 reports
generator phases and NInfer reports prompt and generation phases. Memra
used chunk 128 and Q8 KV/index, ExLlamaV3 chunk 1024 and 16-bit KV unless labeled Q8,
NInfer FP8 KV. llama.cpp used Q8_0 KV and streaming HTTP; first token
means the first nonempty text fragment. The cross-engine sweep was not
interleaved. See the [additional runs](receipts/ada/additional.tsv).

```sh
cd receipts/ada
python3 ../../tools/ada_compare.py bank-warm/*.decoded.jsonl exl-warm/*.jsonl ni-warm/*.decoded.jsonl
python3 ../../tools/ada_compare.py ni-warm/speed-k0.decoded.jsonl baselines/llama-[01].jsonl nvfp4-piece/speed-*.decoded.jsonl
python3 ../../tools/ada_compare.py exl-warm/*.jsonl exl-q8/*.jsonl
```

ExLlamaV3 plain and MTP2 produced the same text on 4/26 requests with
16-bit KV and 1/26 with [Q8 KV](receipts/ada/exl-q8/). Switching from 16-bit
to Q8 preserved 1/26 plain texts and 4/26 MTP2 texts. The [timings](receipts/ada/exl-cache.tsv)
therefore compare repeatable runs on the same prompts, not identical outputs.

The [three alternating A/B pairs](receipts/ada/ab-bank/summary.json)
isolate the expert-bank change at depth two on the same warmed suite.
The median paired decode ratio was 1.055 and wall ratio 1.058. Each run
accepted 1,640 of 2,848 drafts on timed prompts. All 26 token sequences
and stop offsets matched across the six processes. The directory includes
the 250 ms device samples, invocation hashes and request receipts.

The next [three alternating pairs](receipts/ada/ab-dense/summary.json)
compared the specialized two-to-four-row BF16 projections against the
previous binary at depth two. Median decode rose from 159.17 to 164.32
tok/s and median wall throughput from 150.05 to 154.61 tok/s. The median
paired ratios were 1.035 and 1.033. All 26 continuations, stops and
per-request acceptance counts matched across six runs. Timed requests
used 1,424 rounds and accepted 1,640 of 2,848 drafts in every run.
The [GPU gate](receipts/ada/dense-sm89.tsv) covers packed expert routing,
short projections and chunked speculative prefill.

Pairing two weight rows in the first hyper-connection stage improved
MTP2 again. Across [three more alternating pairs](receipts/ada/ab-hc2/summary.json),
median decode rose from 164.95 to 167.82 tok/s and wall throughput from
155.17 to 157.66 tok/s. Median paired ratios were 1.017 and 1.016. All
six processes matched on tokens, stops and per-request acceptance counts.
The [boundary suite](receipts/ada/hc2-edges/) matched eager decoding on
18 prompts at depths 1, 2, 3 and 8. On [Ada](receipts/ada/hc2-sm89.tsv)
and [Blackwell Laptop](receipts/gpu120-hc2.tsv) the two-to-four-token
stage matched independent one-token launches bit for bit.

In a separate run, [Memra with a Q4 DFlash2 drafter](receipts/ada/dflash2/matched.tsv)
peaked at 145.90 decode tok/s at depth three versus 112.93 plain and
166.09 MTP2. The [timed requests](receipts/ada/dflash2/acceptance.tsv)
took 1,440 DFlash2 rounds versus 1,424 MTP rounds. DFlash2 spent 3.30 s
drafting and 18.40 s verifying versus 2.36 s and 16.22 s for MTP2.
Both controls and all three DFlash2 depths matched plain tokens and stops.

[NInfer-all](receipts/ada/ni-all/matched.log) used its own WaveCut
IQ4_XS weights and FP8 cache. Its BF16 DFlash2 attachment raised decode
from 255.96 to 262.19 tok/s and wall throughput from 248.17 to 253.43.
The backend reported 614 accepted tokens from 2,068 drafts in 517 rounds.
All 26 continuations and stops matched plain. The
[attachment comparison](receipts/ada/ni-all/attachment.json) checks the
1,271 object hashes and binding map across two builds with distinct IDs.
On the plain arm, [math](receipts/ada/ni-all/math-k0.jsonl) scored 36/40.
The [paired comparison](receipts/ada/ni-all/versus-pub.log) against Memra
on the published checkpoint gave 69 versus 75 correct choices and tail KL
0.03277 versus 0.03059. The interval for the KL difference included zero.

The [exact-indexer depth sweep](receipts/ada/depth.tsv) kept all 26
continuations and stop offsets identical to eager decoding at each depth
from two through eight. Depth two led at 159.1 decode tok/s and 146.9 wall
tok/s. Increasing depth to eight cut rounds from 1,424 to 1,094, but raised
total verification time from 16.97 to 24.80 seconds and draft time from
2.38 to 6.87 seconds over the timed cases. At a 3,049-token fill, [K=3](receipts/ada/exact-pub-k3/verify-bit-deep-pub.tsv)
and [K=8](receipts/ada/exact-pub-k8/verify-bit-deep-pub.tsv) each matched all
24 plain verification rows bit for bit.

In the [Ada kernel profile](receipts/ada/nsys-pub.csv), multi-row BF16
projection accounted for 36.1% of GPU kernel time. The hyper-connection
read gate's first and third multi-row stages together accounted for 12.7%.
The [section profile](receipts/ada/spec-profile-k2-pub.tsv) is a separate
instrumented run; those section percentages use attributed wall time.

The [original Memra NVFP4 run](receipts/ada/nvfp4-warm/speed-k0.meta.json)
matched eager generation in graph mode, but depth two changed six of
eight distinct prompts. After the co-prefill repair, [depth two](receipts/ada/nvfp4-piece/speed-k2.jsonl)
matched [plain](receipts/ada/nvfp4-piece/speed-k0.jsonl) on all 26 token
sequences and stop offsets. Only the repaired pair appears above.
The llama.cpp [plain](receipts/ada/baselines/llama-0.jsonl) and
[MTP](receipts/ada/baselines/llama-1.jsonl) texts matched each other
on just one of 26 requests. Both were repeatable, but their timings
describe different continuations.

The [NInfer scorer](tools/ninfer_panel.cpp) captured physical BF16 logits
before normalization. The public 248,077-row argmax matched and the worst
checked log-probability error was [0.00000715 or less](receipts/ada/ni-fidelity/ni-panel.log).
Scoring all physical rows gave [0.049344 KL and 269/288 top-1](receipts/ada/ni-fidelity/ni-panel.jsonl);
it answered [76/120 choices](receipts/ada/ni-fidelity/ni-choice.jsonl) correctly.
Those scores include its different checkpoint and arithmetic.

On this same GPU, Memra BF16 with the published EXL3 checkpoint scored
[0.030590 KL and 270/288 top-1](receipts/ada/pub-fidelity/panel.jsonl)
and [75/120 choices](receipts/ada/pub-fidelity/choice.jsonl). The paired
[KL difference](receipts/ada/ni-v-pub.txt) versus NInfer-4090 was
−0.018754 (95% interval −0.032225 to −0.009454). The first
[12 fresh and extended prefixes](receipts/ada/pub-fidelity/dumps.sha256)
had identical logits. Graph and depths two and eight also matched
[plain generation](receipts/ada/pub-tail/test-k0.jsonl) on all 18
boundary prompts.

On the same published weights, [ExLlamaV3 with 16-bit KV](receipts/ada/exl-fidelity.jsonl)
scored 0.029923 KL, 275/288 top-1 and 75/120 choices. Compared with Memra,
the [paired KL difference](receipts/ada/pub-v-exl.txt) was −0.000666
(95% interval −0.004745 to +0.002636). The engines chose the same letter
104 times and each won four questions. ExLlamaV3 retrieved both codes
exactly and passed all seven interval-merger tests.

At the same 1,024-token math budget, [llama.cpp plain](receipts/ada/math/llama.jsonl)
and [ExLlamaV3 plain](receipts/ada/math/exl-published-k0.jsonl) scored 40/40.
[Memra plain](receipts/ada/math/memra-published-k0.jsonl) matched
[Memra depth two](receipts/ada/math/memra-published-k2.jsonl) on all 42
continuations and stops, including the two warmups. Memra
and [NInfer-4090 plain](receipts/ada/math/ninfer.jsonl) each scored 39/40.
Both answered 12 instead of 11 on Hebrew question 99. NInfer-4090
[retrieved the code](receipts/ada/baselines/ni/short-retrieval-k0.decoded.jsonl)
at both lengths, but added prose at 14,549 tokens and failed exact formatting.

The Memra HTTP [cache isolation probe](receipts/ada/pub-ple/http.cache.jsonl)
reported 0/0/26 reused tokens for salts A/B/B. All seven [subsequent requests](receipts/ada/pub-ple/http.jsonl)
reported the expected prompt length and zero cached tokens. Retrieval was
exact at 3,049 and 14,549 tokens. Both llama.cpp [plain](receipts/ada/llama-m0.jsonl)
and [MTP](receipts/ada/llama-m1.jsonl) also retrieved both strings on the
unprimed suite. All three generated interval mergers passed the seven
isolated cases in `tools/ada_quality.py --code`.

## Tiny reference

`memra model verify tiny --against qwen4_moe --out tiny` runs the CPU
fixture twice and compares all 384 logits with the [pinned oracle](../../crates/memra-cli/tests/fixtures/tiny-oracle/qwen4_moe.tsv).
The [exporter](tools/q4_fixture.rs) emits the deterministic inputs and a
separate file of reference outputs. The [oracle](tools/q4_tiny_oracle.py)
loads the inputs into Transformers 5.27.0 `Qwen4MoeTextModel` on CPU.
It assembles the MTP projection pair, decoder and mixer separately because
Transformers omits the MTP wrapper. The reference outputs enter only after
the oracle's forward pass, for comparison. All four wide trunk states and
the draft state matched within 4.77e-7 absolute error. Main and MTP maximum
logit errors were 1.50e-7 and 7.46e-8 or less. All six argmaxes agreed.
See [version and comparison log](receipts/tiny/hf.log).

The fixture has three token positions, 64 vocabulary rows and a tied test
head. It exercises the text math, not the checkpoint's separate head,
EXL3 storage, vision or indexer eviction. The F32 tolerance is 1e-5 absolute
plus 1e-5 relative. No reduced-precision checkpoint tolerance is inferred.

The separate [checkpoint probe](tools/ada_checkpoint.py) rehashed each
manifest and compared all 248,320 final logits on IDs `[1,2,3,4]` on
the RTX PRO 6000. ExLlamaV3 and both native programs chose token 5.
Against ExLlamaV3 1.7.4 the native F32 maximum absolute errors were
[0.622045](receipts/probe-v2-published/comparison.json) and
[0.053630](receipts/probe-v2-quality-443/comparison.json), respectively.
These are different arithmetic programs. Neither comparison passes the
F32 band or qualifies the packed checkpoint.

The [embedding check](receipts/embedding-v1.json) isolates the shared
six-bit token table before the first layer. The native Rust ring decoder
and butterfly matched ExLlamaV3's CPU `dequant_rows` bit for bit on all
248,320 × 2,048 values, including the padded vocabulary rows. This tests
the codec independently of model loading, the GPU lookup and later layers.
To repeat from the repository root with the ExLlamaV3 1.7.4 source tree:

```sh
tools=research/modelplan-onboarding-qwen4-exl3-20261215/tools
cargo build --release -p memra-quant
deps=${CARGO_TARGET_DIR:-target}/release
rustc --edition 2024 -O --extern memra_quant="$deps/libmemra_quant.rlib" \
  -L dependency="$deps/deps" "$tools/ada_embedding.rs" -o "$deps/ada_embedding"
OMP_NUM_THREADS=6 python "$tools/ada_embedding.py" "$TARGET" \
  "$EXLLAMA/exllamav3/modules/quant/exl3_lib/ngram_codec.py" "$deps/ada_embedding"
```

The [published](receipts/trace-v3-published/f32.tsv) and
[candidate](receipts/trace-v3-quality-443/f32.tsv) traces follow the last
row of `[1,2,3,4]` through both sublayers of block zero and all 40 block
outputs. Both engines reproduced their own uninstrumented last-row logits
byte for byte. The first observed difference is the attention input mixer:
the embeddings match, but the mixed values differ by up to `1.205e-3`.

The [CPU check](tools/ada_hc_reference.py) recomputes the two mixer reads
in float64 from the checkpoint and each engine's own incoming streams.
On [both](receipts/trace-v3-published/hc.json)
[targets](receipts/trace-v3-quality-443/hc.json), maximum first-read error
was `4.43e-7` or less for Memra and `1.205e-3` for ExLlamaV3. Rounding
the CPU result to half still leaves 171 of 2,048 ExLlamaV3 values
different. This isolates a difference before the recurrent mixer; it
does not explain the entire logit gap or qualify the packed program.
The `vs_double` error uses float64; its mismatch count compares F32 bit
patterns after conversion. Reproduce after `ada_checkpoint.py`, with
`REFERENCE` pointing to that run and `TRACE` a new directory:

```sh
python "$tools/ada_trace.py" "$TARGET" "$TRACE" "$REFERENCE" "$GATE" \
  --gate-sha256 "$GATE_SHA256"
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' python "$tools/ada_hc_reference.py" \
  "$TARGET" "$EXLLAMA/exllamav3/modules/quant/exl3_lib/ngram_codec.py" "$TRACE" "$REFERENCE"
```

The [block-zero CPU replay](tools/ada_gdn_reference.py) decodes MUL1
tiles and both Walsh transforms, then evaluates the four-token recurrence
in trained head order, the residual update, the second mixer and the
shared and routed experts. Weight reconstruction uses F32, with one
BF16 rounding for the BF16 trunk. Activation math uses float64.

| Maximum absolute difference, last token | Memra F32 | Memra BF16 | ExLlamaV3 |
| --- | ---: | ---: | ---: |
| Recurrent output from token IDs | 9.77e-7 | 4.11e-7 | 8.50e-3 |
| Expert output from the captured mixer row | 7.04e-8 | 1.59e-7 | 9.96e-5 |
| Expert output from token IDs | 8.25e-8 | 2.86e-7 | 7.77e-4 |

Each entry bounds both the [published](receipts/trace-v3-published/gdn-moe.json)
and [candidate](receipts/trace-v3-quality-443/gdn-moe.json) runs. ExLlamaV3
is compared to the F32 reference. The CPU router picked the same ordered
eight experts for every input; these are recomputed choices, not device
traces. The smaller local error for ExLlamaV3 shows that the incoming
activation accounts for much of the difference at this site.

```sh
# Set ROWS to the matching trace-v3-*/rows.sha256 file for the archived run.
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' python "$tools/ada_gdn_reference.py" \
  "$TARGET" "$EXLLAMA/exllamav3/modules/quant/exl3_lib/ngram_codec.py" \
  "$TRACE" "$REFERENCE" --rows "$ROWS"
```

## Numeric gates

On the published checkpoint, F32 short-row projections originally changed
all [24 verification rows](receipts/before-f32/verify-bit-deep-f32.tsv).
The greedy continuation first differed at index 21 of `queue-0`. Matching
single-row dispatch for the affected projections restored bit identity on
[F32](receipts/after-f32/verify-bit-deep-f32.tsv) and
[BF16](receipts/after-bf16/verify-bit-deep-bf16.tsv). This gate seeds 41
tokens and checks K=2 against plain rows. The `smoke-*`, `graph-*` and
`after-*-k2` receipts record the six short continuations and stop offsets.
These are diagnostic runs, not performance measurements.

At 3,049 tokens the indexer GEMM changed [22 of 24 K=3 verification rows](receipts/deep-3-default/verify-bit-deep-probe.tsv).
Keeping the single-row reduction fixed this with both [device](receipts/deep-3-idxgemm=0/verify-bit-deep-probe.tsv)
and [host](receipts/deep-3-idxdec=0,idxgemm=0/verify-bit-deep-probe.tsv)
selection. On the RTX PRO 6000, all 384 rows matched after the repair:
24 rows × depths 1–8 × two checkpoints. See `receipts/exact-*-k*/` for
each depth. Graph and all eight depths matched the six plain sequences
and stop offsets on [published](receipts/exact-published/) and
[candidate](receipts/exact-quality-443/). The [co-prefill gate](receipts/gpu120-piece.tsv)
covers 8-, 17- and 32-token chunks with a rolling wide-state buffer.
At chunk 128 on the workstation, both [published](receipts/piece-tail-published/)
and [candidate](receipts/piece-tail-quality-443/) matched plain generation
on all 18 boundary prompts for graph, K=2, K=3 and K=8. The [input hashes](boundary-inputs.sha256)
bind the tail lengths 1–9 and rolling-buffer crossings.

On the same workstation, [12 fresh and extended candidate prefixes](receipts/panel-reuse-443.txt)
gave the same SHA-256 over every F32 logit. The extended pass reused 22,784
tokens at exact chunk boundaries. `tools/ada_fidelity.sh` compares both
outputs on the current checkpoint and device before enabling reuse.

Keeping the full draft head won the workstation depth-two sweep. With
16K, 32K and 64K aligned shortlists, the published model took 1,788,
1,672 and 1,566 rounds versus 1,390 with the full head. The candidate
took 1,816, 1,710 and 1,610 versus 1,412. Each shortlist matched all
26 full-head continuations and stop offsets; reduced acceptance outweighed
the lower draft cost. See `receipts/block-*/speed-k2.jsonl` and the
corresponding input and shortlist hashes in `speed-k2.meta.json`.

The [physical RTX 4090 sweep](receipts/ada/trim.tsv) reproduced the result.
With the published weights, the full head accepted 1,640/2,848 drafts.
The 16K, 32K and 64K heads accepted 1,232/3,652, 1,352/3,420 and
1,468/3,188, respectively. All four arms generated identical continuations
and stops. The [short BF16 projection gate](receipts/gpu120-dense.tsv)
also passed. On the workstation, its [published](receipts/dense-tail-published/)
and [candidate](receipts/dense-tail-quality-443/) boundary runs matched
plain execution for graph and depths one through three. For matching
depths two and three, the earlier build's acceptance counts did not change.

The [CUDA gate](receipts/gpu120-head.tsv) includes routed MUL1 weights,
non-monotone expert IDs and the existing Qwen4 regression cases. The
[head probe](receipts/head-integrated-120.log) checks the packed K6 and K8
two-, three- and four-row products against the original single-row reduction
on an RTX 5090 Laptop. The probe times the head alone.

The first attempt to combine the four-tile and shared-memory expert paths
in one CUDA kernel [returned NaNs](receipts/bank-diff-120.log) even though
the isolated implementation matched. Keep the four-tile implementation in a
separate kernel. The [split-kernel probe](receipts/bank-split-120.log)
compares every F32 output bit against the generic product at each tested
shape, alternating launch order. The `ILP4` rows exercise the actual kernel
for 3.5-, 4- and 5-bit banks with 1, 3 and 32 input rows. The `ILP2` rows
are a research alternative. The probe uses synthetic weights; measured
kernel times do not predict the speed of a full generation request.

The CPU fixture is the pack's only reference record. Real checkpoint,
rewrite and serving gates remain pending. These experiments exercise text only.

## Receipt conventions

The [receipt manifest](receipts.sha256) covers the archived files after
replacing machine-specific path prefixes with relative paths and omitting
the device UUID from the published hardware row. Original
input, model, raw dump and executable digests refer to their unmodified
bytes. The artifact locks predate the CPU reference record; their recorded
support field describes the pack at inspection time.
For math receipts, `text_sha256` identifies the original UTF-8 completion.
The archive keeps the final answer line and score instead of the worked solution.
