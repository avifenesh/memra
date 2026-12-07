# Inkling 2 Small solo expert transfers and residency

All timings use the sponsored RTX PRO 6000, the pure Mel 3.17 bpw checkpoint, Q8 keys and values, and short prompts. The primary session reserves 262,144 positions. The qualified Layby results are 16.76–16.95 solo decode tok/s at 1.91–1.94 s median TTFT and 27.95–28.16 aggregate at four users with 3.91–3.92 s median TTFT. [Solo HTTP verification](../c1-q8-solo-projections/original-client-check.json) · [Four-user budgets and HTTP results](../c4-q8-joint-shortlist/qualified-limits.json)

Four identical late positions in two experiments moved 740.04 MB of expert weights per step on average. Grouping uploads reduced calls from 542.25 to 120.50 and idle intervals between weight copies from 8.96 to 3.02 ms. Active copy duration increased from 23.40 to 25.55 ms. All expert bytes still came from pageable host memory and CUDA recorded zero kernel overlap. On the separately qualified solo projection path, the same payload took 23.26 ms in 542.25 copies and accumulated 7.65 ms of idle time between copies. [Matched CUPTI measurements](host-transfers.json)

The measured registered-host link rate of 56.09 GB/s prices those bytes at 13.19 ms. Serial CPU packing would need to sustain 59.87 GB/s to pay for itself against the grouped-upload control. Two orders of 30 four-user grants each sustained 40.67 GB/s with one expert per pack and 44.58 GB/s with 2.67 experts per pack. If those rates transfer to solo service, reusable host packs or overlapping preparation must absorb at least 4.24–5.84 ms per token to break even on transfer service. Direct registration can avoid a packing copy. [Crossover arithmetic and preparation counters](packing-budget.json)

## Decode time budgets

Forty solo tok/s permits 25 ms per output token. One hundred aggregate tok/s at four users permits 40 ms per four-token step. The table applies a uniform kernel speedup across the traced steps, perfect overlap within each layer, and registered-link service. It solves for the uniform reduction in expert bytes that meets each deadline on the mean of four solo or two joint steps. Exposed link time is spread across layers. The eight most expensive layers account for 33% of solo exposure and 32% of four-user exposure. These data describe short-context steps. [Per-layer timing model and inputs](target-budget.json)

| Kernel speedup | Expert bytes to avoid for 40 solo | Expert bytes to avoid for 100 aggregate |
| --- | ---: | ---: |
| 1.10× | 60.4% | Kernel time exceeds 40 ms |
| 1.25× | 37.9% | Kernel time exceeds 40 ms |
| 1.50× | 16.7% | 69.4% |
| 2.00× | 0% | 57.6% |

At measured kernel times, the ideal layer-local overlap model gives 29.24 solo and 45.26 four-user aggregate tok/s. At four users, the full 30-grant windows averaged 2.827 GB per step. Even a schedule that overlaps all layers needs to remove at least 583 MB per step to transfer the rest in 40 ms at the measured link rate. The 53.82 ms of serialized kernels across the two marked joint steps also exceeds the deadline by 13.82 ms. [Four-user physical budget](../c4-q8-joint-shortlist/qualified-limits.json)

## Native route capture

The archived synchronous route fixture has the correct cohort, revision and mask for 6,614 fixed experts. Starting empty with all 426 retained slots available, an LRU replay matched native misses and upload bytes on only 22 of 252 solo grants and 6 of the 120 late grants. Live prefill can change initial ownership. The frozen replay does not establish savings from a new residency policy on the measured solo path. [Replay results](frozen-replay.json)

Native `d31f2473bd` exposes the ordered, host-visible expert IDs on ordinary one-token append requests. The opt-in reuses the route readback already required for offloaded experts. The four-case diagnostic uses the original Layby entry point and excludes instrumented wall times from the throughput results. It records all 48 layers, eight ranks per layer, original client IDs, native work counters and the active borrowed-cache tier bracketing the late window. The offline analysis prices the minimum traffic possible with fixed GPU placement, optimally warm retained slots and perfect foreknowledge. [Native patch](native.patch) · [Capture and replay checks](protocol-check.json)

An independent four-user crossover on the six-rule pinned baseline earned 0.51% and 0.64% from fusing the gate and up projections. The fused runs reached 23.06 and 23.07 aggregate tok/s. All 28 full-output checks agreed, both orders matched 30 late grants, and both local and hosted references scored 3/4 with one capped response. The faster 28 tok/s serving configuration has its own receipts. [Original four-client records and paired verification](../c4-q8-expert-products/separate-fused-verified.json)

The offline build passed 87 engine tests and 13 protocol tests. Seven engine tests were skipped. The sponsored server authenticated the executable and composed runtime, then checked four request shapes through the deployed adapter before GPU execution. Job `c49c7a54` is queued on the sponsored GPU. [Build receipt](cache-build.json) · [Deployed protocol verification](composition.json) · [Job receipt](job.json)

The separate four-user grouped-product crossover gained 0.33% in the first order and lost 0.07% in the reverse order. Both orders matched 30 late grants and passed all 28 full-output checks. Grouped products alone do not qualify for a cumulative speedup. [Paired four-user verification](../c4-q8-expert-products/separate-grouped-verified.json)

## Deployed capture initialization

The first sponsor job exited before GPU model load because the solo reference stored the parent report hash while the capture driver attempted to read the policy hash directly from it. The repaired driver authenticates the parent report, compares its policy hash with the independent serving reference and hashes the actual deployed policy file. The sponsor-side test now executes the normal capture initializer to its model-load boundary as well as checking four wire requests. Corrected job `0d73bf20` was queued with the same native binary. [Failed attempt](attempts/c49c7a54/c4-error.json) · [Initialization check](composition.json) · [Corrected job](job.json)
