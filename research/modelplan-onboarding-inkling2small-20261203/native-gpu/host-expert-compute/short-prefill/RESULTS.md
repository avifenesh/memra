# Inkling 2 Small on Memra · 2026-12-06

The measured configuration uses the Mel EXL3 3.17 bpw checkpoint at `16555f40a5860090da898f1bafec667a271fc402`, Q8 KV and one sponsored RTX PRO 6000 Blackwell Server Edition. Memra was configured for 262,144 tokens. The timed requests used short prompts.

## Serving measurements

| Workload | Median TTFT | p95 TTFT | Decode tok/s | Whole-burst tok/s |
| --- | ---: | ---: | --- | ---: |
| One request, 145 prompt tokens | 1.549 s | — | 16.960 | — |
| Eight concurrent Layby requests, 12 output tokens each | 8.501 s | 13.048 s | 18.878 aggregate after token 2 | 5.415 |
| Eight concurrent Layby requests, 64 output tokens each, 77 donor slots, two timed runs | 20.77 / 19.01 s | 34.90 / 31.71 s | 12.84 / 12.64 aggregate after token 34 | 7.05 / 7.47 |
| Same 64-output workload, 333 donor slots, two timed runs | 26.85 / 25.99 s | 46.75 / 45.58 s | 5.63 / 5.72 aggregate after token 34 | 4.32 / 4.42 |

Whole-burst throughput includes prompt processing and time to first token. On the 12-output workload, the two continuation rates were 18.8782 and 18.8784 tok/s. Quality checks covered the first logit vector and 12 generated IDs on each of eight inputs. [Serving summary](transport/native/summary.json) · [Per-burst observations](transport/native/burst-8.json) · [Continuation calculation](retained-transfer/divergence/transfer-budget.json)

The 64-output placement comparison completed in the order 77, 333, 333, 77. All four timed bursts matched the same 512 generated IDs, and all three model loads matched the 56 sampled full-vocabulary logit hashes. Pairing each 77-slot control with its adjacent 333-slot run gives 2.28× and 2.21× late decode throughput and 1.63× and 1.69× whole-burst throughput. Both 77-slot controls also had lower median and p95 TTFT. [Timing reconstructed from client logs and checked against Memra](retained-transfer/divergence/native-visits/native-homes/backed-slots/control-return.json)

Six of the eight users received their first token in the first prompt grant. Their median first-to-second-token gap was 14.63 s on the initial 77-slot run and 13.18 s on the repeat. The two users who finished prefill in the second grant waited 0.50 s and 0.48 s respectively. Median late inter-token latency across the clients was 0.620 s and 0.613 s. The single-grant test tracks this early stall alongside TTFT. [Initial client token arrivals](retained-transfer/divergence/native-visits/native-homes/backed-slots/control-timed-turns.jsonl) · [Returning client token arrivals](retained-transfer/divergence/native-visits/native-homes/backed-slots/return-timed-turns.jsonl)

## RTX operator measurements

| Paired workload | Control | Candidate | Speedup |
| --- | ---: | ---: | ---: |
| Two-row BF16 projection, warm cache | 73.70 µs | 24.54 µs | 3.00× |
| Two-row BF16 projection, evicted cache | 87.01 µs | 26.59 µs | 3.27× |
| Four-row BF16 projection, warm cache | 98.27 µs | 34.82 µs | 2.82× |
| Four-row BF16 projection, evicted cache | 116.70 µs | 35.84 µs | 3.26× |
| Six-row BF16 projection, warm cache | 139.23 µs | 53.25 µs | 2.61× |
| Six-row BF16 projection, evicted cache | 165.86 µs | 55.30 µs | 3.00× |
| Eight-row BF16 projection, warm cache | 145.41 µs | 55.30 µs | 2.63× |
| Eight-row BF16 projection, evicted cache | 182.24 µs | 59.39 µs | 3.07× |
| Three-request expert exchange, 11,985,408-byte slot | 102.11 ms | 75.86 ms | 1.35× |
| Three-request expert exchange, 15,966,720-byte slot | 117.92 ms | 88.59 ms | 1.33× |

The grouped projection matched the raw GPU reference exactly at 2, 4, 6 and 8 rows in both cache conditions. The exchange candidate retained logical ownership of the backing buffers across requests, eliminating 1.29 GB and 1.44 GB of host restore copies at the respective widths. The operator measured byte readback between requests. [Projection trials and timing distributions](narrow-columns/native-grouped/group-shared-report.json) · [Expert exchange trials](retained-transfer/divergence/native-visits/native-homes/owned-report.json)

## Eight-user follow-up

The 64-output Layby run compared 77 versus 333 donor slots at fixed GPU weight capacity. Its first attempt reached native startup and failed to resolve a disk-backed shard. The loader now places sparse weight files in the active repository's `blobs` directory. Memra's indexed reader accepted the corrected layout across both preload waves on the RTX and rejected an external shard. Linux verified the candidate placement against real checkpoint bytes. [RTX native reader check](retained-transfer/divergence/native-visits/native-homes/shard-pair/guest-reader.json) · [Checkpoint readback](retained-transfer/divergence/native-visits/native-homes/shard-pair/file-home-check.json)

The corrected 77-slot control passed native readiness and admitted eight sessions. One session had a 262,144-token capacity and the other seven had capacities of 209–884 tokens for this short-prompt workload. Both KV caches reported Q8. At handoff, the guest had 10.34 GB available RAM and 4,340 MiB free VRAM. Staging 29 device shards read 247.136 GB of publisher data to retain 97.153 GB. The host wave read another 221.327 GB to retain 149.351 GB. Both waves completed before the first client request. [Native readiness and memory measurements](retained-transfer/divergence/native-visits/native-homes/backed-slots/control-ready.json) · [Per-shard device measurements](retained-transfer/divergence/native-visits/native-homes/backed-slots/control-device-transfer.json)

In the first timed 77-slot control, eight Layby clients generated 64 tokens each. TTFT was 20.77 s median and 34.90 s p95. The entire burst delivered 7.05 aggregate tok/s. The last 30 steps delivered 12.84 aggregate tok/s across all eight clients, measured from token 34 through token 64. All 512 generated IDs matched the control warm-up. Each prompt also reproduced its 12 previously recorded IDs. [Timed native and HTTP counters](retained-transfer/divergence/native-visits/native-homes/backed-slots/control-timed-http.json) · [Per-client arrivals and IDs](retained-transfer/divergence/native-visits/native-homes/backed-slots/control-timed-turns.jsonl)

The two prompt passes prepared 198.97 GB of expert weights in 25.91 s and spent 2.31 s waiting for reusable upload buffers. The final 30 eight-client decode steps uploaded 184.54 GB, averaging 6.15 GB per step, with a median native round trip of 618.16 ms. This run identifies host gather time as a target for TTFT and expert traffic as a target for sustained generation. [Per-pass and per-step measurements](retained-transfer/divergence/native-visits/native-homes/backed-slots/control-timed-http.json)

The first timed 333-slot run admitted the same eight clients and matched all 512 output IDs and all 56 full-vocabulary head hashes. Its TTFT was 26.85 s median and 46.75 s p95, its late continuation rate was 5.63 aggregate tok/s, and the entire burst delivered 4.32 tok/s. The measured serving baseline remains 77 slots. [First candidate burst](retained-transfer/divergence/native-visits/native-homes/backed-slots/candidate-timed-0-http.json) · [Per-client arrivals](retained-transfer/divergence/native-visits/native-homes/backed-slots/candidate-timed-0-turns.jsonl) · [Completed placement and logit checks](retained-transfer/divergence/native-visits/native-homes/backed-slots/control-return.json)

The second timed 333-slot burst reproduced all 512 IDs and reached 5.72 aggregate tok/s after token 34, with 25.99 s median TTFT, 45.58 s p95 TTFT, and 4.42 tok/s over the whole burst. Its 30 late steps issued 58,900 expert uploads and took 1,391 ms median. [Second candidate burst](retained-transfer/divergence/native-visits/native-homes/backed-slots/candidate-timed-1-http.json) · [Per-client arrivals and output IDs](retained-transfer/divergence/native-visits/native-homes/backed-slots/candidate-timed-1-turns.jsonl)

Returning to 77 slots reproduced the initial control's 184.54 GB and 38,507 expert uploads over the 30 late steps. Median native step time was 612 ms. Across the sampled late interval, the four gather workers used 0.81 CPU cores on average, device-wide SM activity averaged 72.3%, and PCIe receive traffic averaged 10,834 MB/s. The process reported zero disk-read bytes and the workers recorded zero major faults during the covered interval. The two 333-slot runs used 1.87 and 1.85 gather cores and recorded 28.8% and 29.8% SM activity during their late intervals. [Timed return to 77 slots](retained-transfer/divergence/native-visits/native-homes/backed-slots/return-timed-http.json) · [Phase-aligned CPU and device samples](retained-transfer/divergence/native-visits/native-homes/backed-slots/burst-phases.json)

Over those last 30 steps, 333 slots cut expert upload volume by 8.5%, from 184.54 to 168.80 GB. Upload calls increased from 38,507 to 58,883 and median native step time rose from 618 to 1,418 ms. In the part of the burst where all eight users had received token 34 and none had received token 64, device-wide SM activity averaged 77.1% at 77 slots and 28.8% at 333. The 333-slot gather workers used 1.87 CPU cores on average during that interval. A same-placement follow-up will compare separate field uploads with two contiguous source ranges per eligible retained expert. It checks per-step calls, byte counts, client timings and 56 full-vocabulary heads. [Server-aligned device and CPU samples](retained-transfer/divergence/native-visits/native-homes/backed-slots/burst-phases.json) · [Copy comparison protocol](retained-transfer/divergence/native-visits/native-homes/shard-pair/decode-copy-protocol.json)

Replaying the native cache’s actual fill assignments on archived eight-user routes gives a narrower estimate for this change. On synchronous and staggered routes, sending two source ranges per fill would avoid 1,431 and 1,524 copy calls per late decode step at 333 slots. The corresponding estimates at 77 slots are 884 and 924. These counts cover retained-slot fills and quantify the opportunity before the RTX timing test. [Per-step fill counts and bytes](retained-transfer/divergence/native-visits/native-homes/backed-slots/decode-fill-price.json)

The next placement comparison holds the 333-slot policy fixed and changes only the disk-backed pair from shards 02+03 to 02+26. Each arm will record client TTFT, continuation rate, full-burst rate, exact output IDs and full-vocabulary logit checks. Its protocol fixture exercised the control–candidate–control order and detected an injected mismatch at token 64. Serving gains from the new placement and the two operators are pending. [Placement comparison](retained-transfer/divergence/native-visits/native-homes/shard-pair/comparison.json) · [Protocol fixture](retained-transfer/divergence/native-visits/native-homes/shard-pair/serving-protocol.json)

On the Linux rig, I repeated the shard-pair gather measurements with each of four native workers pinned to its own physical core. The earlier harness recorded the requested affinity without verifying the worker masks. With the historical page-cache budget, median gather time was 34.24 ms for 02+03 and 17.28 ms for 02+26. The latter was faster in all 12 matched measurements across three held-out decode grants. These times cover native host gathers of the disk-backed ranges. [Pinned CPU measurements](retained-transfer/divergence/native-visits/native-homes/backed-slots/pinned-backing-choice-profile.json)

## Reducing repeated prompt transfers

The eight short prompts contain 3,023 tokens in total. Memra processed them in two grants of 2,304 and 719 tokens. Replaying the archived expert routes through Memra’s native planner predicted 199.26 GB of uploads for the 77-slot control, 0.145% above the 198.97 GB measured on the RTX.

For 333 slots, the same replay attributed 84.65 GB to expert weights needed in both grants. One 3,023-token grant would bring planned uploads from 205.15 GB to 120.51 GB, a 41.3% reduction on these routes. The scheduled RTX test measures median and p95 client TTFT at both widths on the same model load. It also checks 96 generated IDs per burst and 32 full-vocabulary logit vectors. The Linux protocol fixture detected a changed logit and argmax with identical generated IDs. RTX latency and quality for the single grant remain pending. [Native planner replay](retained-transfer/divergence/native-visits/native-homes/backed-slots/prompt-replay.json) · [Protocol verification](retained-transfer/divergence/native-visits/native-homes/shard-pair/joint-width-protocol.json)

The CPU copy benchmark used 423.43 MB of actual checkpoint bytes from seven memory-backed waves in this 333-slot prompt plan. On the Linux Core Ultra 9 275HX, four pinned workers took 13.24 and 12.92 ms in two independent runs. Eight pinned workers with a 256-byte unrolled AVX2 copy took 12.06 and 11.92 ms. The paired speedups were 1.093× and 1.096×, with the candidate faster in all 32 matched rounds. It retired about 35% fewer instructions and used 68–72% more aggregate CPU cycles. All four worker and copy-loop configurations reproduced the reference payload hashes. These measurements cover warm host memory on the Linux rig. [CPU measurements and hardware counters](retained-transfer/divergence/native-visits/native-homes/backed-slots/prompt-workers.json) · [Independent repeat](retained-transfer/divergence/native-visits/native-homes/backed-slots/prompt-workers-repeat.json)

## Serving test on the 77-slot placement

The new RTX test is loading the same checkpoint, binary, 6,614 fixed experts and 77 donor slots. It measures two changes separately and together. The first admits all 3,023 prompt tokens in one grant. The second combines eligible expert uploads into two contiguous ranges during decode. Each configuration serves eight Layby users for 64 output tokens, twice in reverse order on the same model load. Four single-user runs also check the decode change on a 145-token prompt. The measurements cover per-client TTFT, aggregate decode and whole-burst rates, expert bytes and calls, and all 512 generated IDs against the archived control. Each eight-user configuration also checks 56 full-vocabulary logit vectors.

The sponsored guest verified the sealed package and native binary. The Linux protocol fixture detected a changed logit with identical generated IDs. RTX serving measurements for these changes are pending. [Guest package verification](retained-transfer/divergence/native-visits/native-homes/serving-77/guest-package.json) · [Protocol fixture](retained-transfer/divergence/native-visits/native-homes/serving-77/serving-protocol.json) · [Archived control IDs and logit hashes](retained-transfer/divergence/native-visits/native-homes/serving-77/serving-reference.json)

## Which decode transfers can be combined

The native replay located every retained-expert fill in its fixed slab or borrowed cache tier on two archived eight-user routes. At 77 donor slots, uploading nine fields took 1,136 and 1,188 calls per late decode step. Two contiguous ranges required 252 and 264. Grouping the independent ranges by physical layer and destination allocation would require 108 and 112 submissions. These counts cover retained fills, which accounted for 27.0% and 29.4% of all missed expert bytes on those routes. [Native replay, byte counts, destination geometry and selected grants](retained-transfer/divergence/native-visits/native-homes/backed-slots/sparse-fill-replay.json)

Across all 11,818 host experts in the 77-slot placement, Memra's native checkpoint reader verified that the six scale fields make up one source range and the three trellis fields make up the other. Keeping scales resident would leave one trellis upload per retained fill. All 70,908 scale planes were distinct and required 490,116,096 bytes (467.4 MiB). Rebinding the descriptors reproduced all 82,944 CPU reference outputs across 27 projections from nine sampled experts. [Checkpoint-wide binding and CPU projection checks](retained-transfer/divergence/native-visits/native-homes/backed-slots/resident-scales-proof.json)

The first timed 77-slot control reported 4,340 MiB free after host loading. Borrowed expert slots subsequently grew by 4,124 MiB and physical KV grew by 64 MiB. Subtracting those two allocations leaves 152 MiB before other changes in device memory. A 128 MiB scale set selected on eight separate calibration inputs covered 45.8% and 48.3% of late retained fills on the two held-out route replays. The 467.4 MiB full scale set would require a change to the memory budget. [Live allocation deltas and held-out coverage at 32, 64 and 128 MiB](retained-transfer/divergence/native-visits/native-homes/backed-slots/scale-budget.json)

The RTX operator test used the original bytes from three observed layer grants with one, three and five fills. Each method passed full destination readback, including gaps between slots. Ten order-balanced measurements per method yielded these median wall times from host submission through GPU stream completion.

| Expert fills | Nine fields per expert | Two ranges per expert | Batch by destination allocation | One batch per layer | One trellis upload with scales resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.344 ms | 0.338 ms | 0.500 ms | 0.617 ms | 0.340 ms |
| 3 | 1.170 ms | 1.168 ms | 1.722 ms | 1.739 ms | 1.170 ms |
| 5 | 2.075 ms | 2.057 ms | 2.835 ms | 3.049 ms | 2.067 ms |

Two-range copies improved median elapsed time by less than 2% in every grant. Resident scales provided no further median improvement. Both batch strategies returned control to the host earlier but took longer to complete on the GPU in all 30 paired measurements against field copies. The measurements used warmed pageable host memory and exclude serving and model computation. The single-grant serving experiment tests a different lever, eliminating repeated expert bytes during prefill. [RTX copy timings, GPU events, submission times and readback hashes](retained-transfer/divergence/native-visits/native-homes/scale-upload/scale-report.json) · [Transport plans and protocol validation](retained-transfer/divergence/native-visits/native-homes/scale-upload/protocol.json)
