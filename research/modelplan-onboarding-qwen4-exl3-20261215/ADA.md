# Qwen4-35B-A3B on one RTX 4090: where verification time went

The same target graph sped up both drafters. On 14 historical prompts, Tether went from **178.4 to 186.8** decode tokens/s and MTP from **184.5 to 192.3**. In three paired processes per drafter, the graph preserved every output, stop and acceptance boundary. It replays part of the verifier. Drafting and verification still run separately.

I used the [published EXL3 24 GB checkpoint](README.md#artifacts) with the BF16 trunk, packed head, Q8 KV and index, chunk 128, greedy decoding, one fresh request at a time and no TF32 override. The [Tether v4](TETHER.md) processes had `mtp_loaded=false`. MTP ran separately. These are experimental ID probes on December 15–16, 2026, driver 620.70.06. The [float-cache](#changing-the-cache-and-trunk) and [QEngine](#qengine-and-the-cost-of-a-round) sections use different numerical programs.

## When to stop drafting

I tested two different ways to spend less time verifying. Tether computed up to four proposals together and kept a prefix based on cumulative confidence, retaining at least one proposal. MTP generated up to three sequentially and could stop before the first proposal. Both used 0.35, selected on the short prompts. The historical inputs test whether that choice transferred.

| [Five processes per drafter](ada-1216/graph-admit/summary.json) | Short decode | Short wall | History decode | History wall | Short rounds | Short accepted / verified |
|---|---:|---:|---:|---:|---:|---:|
| Tether, eager | 165.6 | 155.9 | 178.0 | 168.2 | 1,378 | 1,670 / 2,708 |
| Tether, draft graph | 167.6 | 157.7 | 180.2 | 170.2 | 1,378 | 1,670 / 2,708 |
| MTP, fixed | 160.3 | 150.9 | 169.4 | 160.0 | 1,272 | 1,796 / 3,816 |
| MTP, guarded | 172.7 | 162.0 | 183.3 | 172.7 | 1,292 | 1,776 / 3,084 |

Guarded MTP gave up 20 accepted tokens and added 20 rounds on the short set. Median verification time fell from 12.94 to 11.67 ms per round. Tether's draft graph cut the draft chain from 2.30 to 2.13 ms per round. It left verification at 11.28 ms. The warmup included 1,015 bitwise draft replay checks over the five Tether processes.

Guarded MTP led the draft-graph Tether arm in all five process comparisons. The prompt-clustered difference for Tether relative to guarded MTP was −3.02% [−7.68, +2.33] on short prompts and −2.64% [−5.92, +0.49] on history. Both intervals include zero. I kept the [fixed MTP outlier](ada-1216/graph-admit/3-mtp.jsonl): `multilingual_ru_glacier` took 5.39 seconds after the first token versus about 3.09 in the other four processes, all with 188 rounds. The [device samples](ada-1216/graph-admit/gpu.csv) do not establish a cause.

I also [replayed the choice of prefix](PREFIX.md) on the eight unique short prompts. Of 116 common starts where MTP advanced farther, admitting more of the same Tether draft could match it at only 12. Recalibration improved first-slot probability estimates. The simulated rate differences for the calibrated policies all included zero in their prompt intervals.

## Making the same verification cheaper

I changed one part of the verifier per build. Each pair toggled the change inside the same binary, with the confidence policies above and eager drafting. Read across a row to compare a change with its own control. Adding the three gains would count overlapping work.

| Change | Drafter | Processes | Short decode, off → on | Paired gain, 95% interval | History decode, off → on | Paired gain, 95% interval |
|---|---|---:|---:|---:|---:|---:|
| [GDN convolution](ada-1216/verify-conv/summary.json) | Tether | 3 | 166.2 → 168.5 | 1.36% [1.22, 1.50] | 178.7 → 180.9 | 1.34% [1.20, 1.48] |
| GDN convolution | MTP | 3 | 172.9 → 174.7 | 1.04% [0.97, 1.10] | 183.8 → 185.7 | 1.03% [0.97, 1.09] |
| [Routed gate/up](ada-1216/verify-glu/summary.json) | Tether | 3 | 166.2 → 171.9 | 3.36% [3.20, 3.51] | 178.8 → 184.9 | 3.38% [3.21, 3.53] |
| Routed gate/up | MTP | 5 | 173.0 → 180.1 | 4.09% [3.82, 4.34] | 184.1 → 191.7 | 4.16% [3.93, 4.37] |
| [Target graph](ada-1216/verify-graph/summary.json) | Tether | 3 | 165.9 → 172.9 | 4.16% [3.77, 4.54] | 178.4 → 186.8 | 4.78% [4.55, 5.01] |
| Target graph | MTP | 3 | 173.7 → 180.4 | 3.85% [3.62, 4.10] | 184.5 → 192.3 | 4.29% [4.18, 4.41] |

* **Convolution.** One launch computes the causal convolution and retains the input history for rejection. The [isolated test](ada-1216/verify-conv/kernel.log) checked output, saved state, raw inputs and roll at widths 2–9. The [rewind test](ada-1216/verify-conv/replay/) recorded 1,350 fused launches in each enabled run.
* **Routed gate/up.** Paired gate and up work feeds the activation and down-input rotation. The [bank test](ada-1216/verify-glu/kernel.log) checked 32 rate/width combinations, including half-integer rates, plus guard regions. Each enabled [rewind run](ada-1216/verify-glu/replay/) exercised 1,800 banks.
* **Target graph.** The [patch](ada-1216/builds/vgraph-v1-89.patch) captures 11 position-independent segments by width, including the recurrent snapshot writes. QSA, PLE, entry, the wide ring and the rewind decision remain eager. The first use of each width runs eagerly. Timings include graph construction. On history, median verification went from 11.50 to 10.87 ms per round with Tether and 11.79 to 11.21 with MTP.

The three sweeps matched plain IDs and stops on 504, 672 and 504 requests, including warmups. Enabled and disabled paths also matched on timed acceptance counts and boundaries. Every rewind run compared all 248,320 logits bitwise with single-step execution after keeping different prefixes. Convolution and gate/up each checked 166 retained rows over 45 rounds. The [graph pattern](ada-1216/verify-graph/replay/pattern.csv) checked 218 over 61, with 583 segment launches in each enabled run. Each test ran both recurrent paths, with the change off and on.

That comparison is internal. Against the [separate saved golden](ada-1216/verify-graph/replay/hidden-gate-graph-mt1.tsv), all 12 configurations agreed on 9 of 10 argmaxes. Row 1 chose 11013 instead of 6646, including in the eager controls. Real checkpoint, rewrite and serving qualification remain open.

### How I timed the pairs

The [short set](tether/speed.jsonl) has eight prompts of 41–70 tokens in both orders, with 192 output tokens each. The [history set](tether/ada-cross/inputs.jsonl) has 14 prompts of 58–920 tokens and 6,016 output tokens, 384 or 512 per request. Every process primed all histories and the short prompts before the 60 timed requests. I reversed the order of the two arms across requests and process repetitions. The four comparisons used 840, 504, 672 and 504 total requests respectively.

Rates are tokens/s. For each process I took the geometric mean of request rates, then the median over processes. Decode excludes the first token and its latency. Wall includes prefill and all output tokens, excluding loading, state allocation and tokenization. I used three repetitions, extending to five when a range divided by its median exceeded 0.5% or the gain was within twice the root-sum-square of both spreads. The gain columns average paired log ratios by prompt, grouping three turns of one conversation and both occurrences of each short prompt. I resampled the eight short or 12 history clusters 20,000 times. These intervals describe variation across prompts, not across machines.

The GPU had warmed up before measured requests. The 250 ms samples include loading and gaps between processes: [admission](ada-1216/graph-admit/gpu.csv) 41–77 °C, [convolution](ada-1216/verify-conv/gpu.csv) 36–76 °C, [gate/up](ada-1216/verify-glu/gpu.csv) 35–76 °C and [target graph](ada-1216/verify-graph/gpu.csv) 36–77 °C. The median SM clock at ≥90% utilization was 2,670 MHz in each campaign.

## Loading, page faults and draft vocabulary

The [residency probe](ada-1216/residency/allocations.tsv) measured 20,291,052,168 live device bytes before adding a drafter. Tether added 787,128,960 at depths 1, 3 and 8. DFlash2 added 151,131,136 at depths 2 and 7. The separate MTP process loaded 723,920,896 additional bytes. The MTP residency probe ran one input; the [other six paths](ada-1216/residency/edges.log) ran 18 each. The experimental [HTTP check](ada-1216/residency/http/) matched the plain text hashes and finish reasons on 30 requests each at depths 2 and 8, with MTP absent.

I tested prefetching the known bonus token's n-gram rows before drafting. In [five interleaved pairs](ada-1216/ple-ab/summary.json), Tether K4 went from 92.94 to 98.57 decode tokens/s on cold pages, but 147.73 to 147.73 when primed. The paired gains were +5.90% [5.30, 6.41] and −0.12% [−0.14, −0.09]. Each pair used eight first visits and 16 primed requests per arm. I checked residency with `mincore` on the mapped table. The [500 requests](tools/ada_ple_report.py) include a second comparison with prefetch off: fixed 147.59, cumulative 0.35 admission 165.16 and cost 4.5 admission 163.05. The [samples](ada-1216/ple-ab/gpu.csv) ranged from 35 to 71 °C, including loads.

In an earlier single warmed sweep per depth, the [draft graph](ada-1216/graph/summary.txt) moved K2 from 154.86 to 157.00 and K3 from 154.04 to 155.84. A [restricted draft vocabulary](ada-1216/compact/published/summary.txt) moved K2 from 155.09 to 156.94 and K3 from 154.48 to 156.45. The compact path skipped the Hebrew and Russian inputs. On the [higher-rate candidate](ada-1216/compact/candidate/), it changed round boundaries for `archive` at both depths, even though the final tokens matched. Keep the full draft head as the control. All verification used the full vocabulary.

## Changing the cache and trunk

I measured next-token letters on 120 questions and grouped-tail KL against the same BF16 support on 288 prefixes. The [panel design](README.md#fidelity) has 24 wiki and 12 code chunks, eight nested prefixes each. These runs used F32 KV and index, with one scoring pass per configuration. Each pass included a four-token control and 12 fresh checks in addition to the 408 scored rows. The 12 hashes matched the corresponding extended rows exactly. The scorer reused 741,888 prefix tokens per pass.

| [Float-cache runs](ada-1216/precision/) | Choices | Top-1 | Grouped KL | Paired KL difference from published BF16, 95% interval |
|---|---:|---:|---:|---:|
| [Published, BF16 trunk](ada-1216/precision/published-bf16/) | 72/120 | 269/288 | .030941 | reference |
| [Published, F32 trunk](ada-1216/precision/published-f32/) | 72/120 | 270/288 | .030520 | −.000421 [−.004052, +.002320] |
| [Candidate, BF16 trunk](ada-1216/precision/candidate-bf16/) | 68/120 | 269/288 | .022072 | −.008869 [−.017590, −.001475] |

F32 changed 18 selected letters, with four wins and four losses. The candidate had five wins and nine losses. The lower KL did not establish a task win. The [paired analysis](tools/ada_quality.py) resamples whole chunks within each domain 10,000 times, seed 4090. The published BF16 result with Q8 caches was [75/120 and .030590](receipts/ada/pub-fidelity/), from a different run.

The BF16 programs matched plain generation with MTP2 on 48 requests per target. The published run used [11 original and five resumed timed prompts](ada-1216/precision/published-tail/continuation.json) for the short set. I use that split for correctness only. The published F32 program completed [18 plain boundaries](ada-1216/precision/generation/test-k0.jsonl); [MTP2](ada-1216/precision/generation/test-k2.jsonl) matched the first 17 through 513 tokens, then failed at 3,049 with [`CUDA_ERROR_OUT_OF_MEMORY`](ada-1216/precision/generation/test-k2.log). The [candidate F32 load](ada-1216/precision/candidate/f32/test-k0.log) failed with the same error. Both logs include the GPU process listing. The earlier [published F32 crash](ada-1216/precision/published-first/f32/f32-plain.log) was a SIGSEGV. The [debugger run](ada-1216/precision/loader/gdb.log) exited normally; the cause is unresolved.

## QEngine and the cost of a round

QEngine 2.4.0 ran [its own KF4 checkpoint](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine/tree/93d42a4a509a2ef71987ef459be52c59ba9e51c9), with [97 file identities](ada-1216/qengine/weights.jsonl), 16,384 context, one slot, VRAM KV and a mapped 20.8 GB n-gram table. These are separate, sequential processes on the same card, one sweep per arm. Each suite had ten initial requests and zero reused prompt tokens. The history prompts themselves had no full-budget priming pass. Temperature samples for this sweep are unavailable. All three speculative history arms differed from plain on **14 of 14** continuations, so the speeds describe different outputs.

| [Bounded runs](ada-1216/qengine/) | Short decode | Short wall | History decode | History wall | History median first token |
|---|---:|---:|---:|---:|---:|
| [Adaptive](ada-1216/qengine/adaptive/) | 382.7 | 367.7 | 214.2 | 196.8 | 122.2 ms |
| [DFlash2 block](ada-1216/qengine/block/) | 384.6 | 369.5 | 287.4 | 281.6 | 24.3 ms |
| [Fixed block 6](ada-1216/qengine/fixed/) | 341.1 | 329.2 | — | — | — |
| [MTP with lookup](ada-1216/qengine/mtp/) | 335.4 | 324.6 | 229.8 | 225.7 | 24.4 ms |
| [Plain mixed head](ada-1216/qengine/plain/) | — | — | 165.5 | 156.5 | 125.2 ms |
| [Plain INT8 head](ada-1216/qengine/int8/) | 218.9 | 215.3 | — | — | — |

Same 16 short and 14 historical requests, geometric means of per-request rates. The [adaptive log](ada-1216/qengine/adaptive.log) shows 69 DFlash2 → MTP and 50 reverse switches across all suites. Only the MTP arm used lookup. Fixed block 6 requests five drafts after initialization. Adaptive and block differed in switch policy and logging, and ran at different times.

On the eight histories where adaptive and block **matched each other**, both returned 3,584 tokens in 948 rounds, with identical step widths and draft counts. Yet median first-token latency was 142.34 versus 26.04 ms, and pooled decode cost was 12.97 versus 9.05 ms per round. That post hoc subset rules out fewer rounds as the explanation there. It cannot distinguish page residency, execution overhead or run order. The next comparison needs explicit page controls and alternating launches.

MTP answered [40/40 math questions](ada-1216/qengine/mtp/math.jsonl). Adaptive and INT8 each answered 39/40 under both strict and numeric scoring. Both gave 14 instead of 69 on `nemo-gsm8k:91`. Adaptive [retrieved both codes](ada-1216/qengine/adaptive/short-retrieval-k2.decoded.jsonl) at 3,049 and 14,549 tokens, adding prose both times. That is 2/2 for retrieval and 0/2 for exact formatting.

The [earlier capture](ada-1216/qengine/earlier/choice.log) stopped at index 2. Its pre-rescore argmax was 33 while the [post-rescore row](ada-1216/qengine/plain/head-check.jsonl) and generated token were 332. The [corrected probe](tools/ada_qengine.py) sets the output budget **after** prefill, checks every step and reads the unconstrained head after rescoring. On fresh identical prefixes the INT4 screen with 16 BF16 rescored entries gave 72/120, 266/288 top-1 and .043983 KL. The [full INT8 head](ada-1216/qengine/int8/) gave 72/120, 267/288 and .040057. Paired KL changed by −.003926 [−.004832, −.003051]. The mixed head is not a full BF16 distribution.

## Replay the receipts

Run from this directory with Python 3.12+ and NumPy:

```sh
python tools/ada_followup.py
```

The [offline checker](tools/ada_followup.py) verifies the [portable manifest](ada-1216.sha256), rebuilds the pair order and admission decisions, joins timestamps with device samples and recomputes the tables and paired intervals. It allows `1e-12` absolute or relative differences in derived floating-point aggregates across math libraries. Counts, byte hashes, continuations and rewind verdicts must match exactly. The retained scores and prefix hashes support reanalysis without distributing evaluation texts, worked solutions or raw logit dumps.

For each [experimental build](ada-1216/builds/), apply its `.patch` to the matching `.revision` in a fresh checkout. The `.sha256` files also identify the original executables. Machine paths were shortened in the research copy and device identifiers omitted. `portable-hashes.tsv` maps changed verifier receipt hashes to the portable copies. The F32 generation driver has a recorded digest distinct from the current campaign script. The original interrupted Tether sweep contributes only its [completed K4 control](ada-1216/admission-control/tether4.jsonl). No measurements here change the supported release or defaults.
