# Reusable expert slots for four-user Inkling decode

The sponsored RTX baseline uses 6,614 fixed experts and up to 426 reusable slots across 48 layers. One set of loaded weights serves all four Layby users. The candidate moves 339 same-layout resident experts into the host-backed pool and uses their former GPU weight budget for 339 additional reusable slots. Memra’s native loader admitted the exact same 84,924,495,360 bytes of fixed weights, base slots and shared upload scratch. Each of the eight borrowed tiers kept its original offsets and physical charge in the 2 MiB page replay. The checkpoint and Q8 key and value formats are fixed. [Native admission proof](static/static.json) · [Candidate policy](static/mean_4GiB-policy.json)

## Held-out decode and prefill

Eight earlier calibration trajectories determined the donor IDs. One frozen selection then ran on all 33 offsets of four distinct evaluation histories. These offsets share route histories. Each replay started with empty mutable slots and used the production four-session visitation and eviction code. The control reproduced the archived transferred and retained-fill bytes at every late step. The four prompts comprise one joint prefill grant of 795 tokens. Each of the 63 following decode grants emits four tokens. [Replay and input identities](static/static.json) · [Native replay driver](static.py)

| Frozen donors | Added slots | Median late H2D reduction | Extra joint prefill | Median net traffic saved per cohort |
|---|---:|---:|---:|---:|
| Conservative ranking | 98 | 4.85% | 1.14 GB | 6.93 GB |
| Mean ranking, 1 GiB budget | 86 | 3.98% | 0.97 GB | 5.64 GB |
| Mean ranking, 2 GiB budget | 171 | 7.75% | 1.95 GB | 10.84 GB |
| Mean ranking, 4 GiB budget | 339 | 13.70% | 3.85 GB | 18.09 GB |

The 339-slot policy saves a median 0.390 GB per late four-token step. Even the least favorable replay saved 13.98 GB over joint prefill and all 63 decode grants. Its GPU weight budget and KV capacity are fixed, while the actual 443-expert disk overlay requires 4.285 GB more tmpfs in the host wave. The boot wave shrinks by 4.287 GB. Historical available RAM leaves an estimated 2.884 GB of host-wave headroom. The loader checks current memory before staging. [Authenticated extent and page check](static/stage-check.json) · [Sparse wave plan](static/staged-placement.json.gz)

## Within-cohort adaptation

A second policy chooses donors after observing 16 or 33 grants in the current cohort. Each displaced weight incurs one device-to-host backup, ordinary reloads and a final host-to-device restore if its original slot is dirty. At a 4 GiB reserve, the 16-grant policy saves 0.332 GB per late step and a median 7.79 GB over the full decode after both directions are charged. The median payback is grant 41. Waiting 33 grants saves 0.419 GB per late step but delays median payback to grant 53. [Causal replay](replay.json) · [Native donor transitions](replay.rs)

The sponsored serving trial brackets the expanded layout with two control loads. Every load uses the same pinned retained uploads, six projection rules, 256K primary reservation, Q8 KV and four short prompts. It records raw HTTP timings, expert traffic, CPU counters, the four answer paths, 28 forced logits and three CUPTI-marked decode steps. The replay results above count bytes. GPU throughput and TTFT for this layout are pending. [Sponsored job](job.json) · [Serving driver](focused_serving.py) · [Deployed protocol verification](composition.json)

## How far expert retention can take four users

At the expanded capacity, the native four-grant decay policy transferred a median 2.282 GB per late four-token step. Giving eight recent grants time-dependent weights increased traffic on all 33 offsets. Weighting those eight grants by router rank also increased traffic on all 33, by a paired median 114 MB per step. Both variants used the native slot replacement code. The two existing comparators reproduced the archived stock traffic byte for byte. The replay passed 22 Rust tests. These 33 offsets use the same four held-out histories. [Rust replay](rank_replay.rs) · [Results by offset](rank-frontier.json)

| Four-user layout and policy | Median host weight traffic per step | Copy time at 56.09 GB/s | Conditional aggregate tok/s with current kernels |
|---|---:|---:|---:|
| 426 slots, native decay | 2.714 GB | 48.40 ms | 43.99 |
| 426 slots, ideal warm retention | 2.019 GB | 36.00 ms | 50.39 |
| 765 slots, native decay | 2.282 GB | 40.69 ms | 47.84 |
| 765 slots, ideal warm retention | 1.507 GB | 26.88 ms | 55.70 |

Ideal warm retention can start with the best possible experts already loaded, see all future routes, and bypass the cache when a fill would increase later misses. Its finite-capacity algorithm also reproduced the archived 426-slot answers and passed 5,000 exhaustively checked small cases. The timing calculation uses two measured eight-projection GPU steps. It gives each layer perfect overlap between kernels and expert copies, grants every copy measured registered-memory bandwidth, and removes host work and idle time. Averaging each layer over 30 steps relaxes per-step timing constraints further. [Calculation and assumptions](retention_frontier.py) · [GPU kernel trace](../c4-q8-scaling/routed-layer-ceilings.json)

For 100 aggregate tok/s, four tokens have a 40 ms budget. At 765 slots, 12 of 33 offsets fit that budget for copies alone with native decay. With ideal warm retention, all 33 fit. On the median offset, uniformly accelerating kernels by 3.24× would reach the budget under the same optimistic assumptions. The range is 2.34–4.00×. Keeping routed kernels at their current duration instead leaves a median 10.54 ms for all other kernels, against 42.36 ms observed. This makes the measured attention, projection and expert-product kernels higher priorities than another rank-scoring sweep. Cross-layer prefetch or a different placement would change the calculation. [Target budgets](rank-frontier.json) · [Projection experiment](../c4-q8-register-projections/RESULTS.md)

## Bandwidth targets for the fixed checkpoint

Replacing measured kernel durations with ideal weight reads gives a separate engineering target. The model counts actual packed dense weights, the emitted vocabulary head and each distinct expert once per layer. It uses nominal RTX PRO 6000 Server Edition memory bandwidth of 1,597 GB/s and measured registered host copy throughput of 56.09 GB/s. Full memory bandwidth, exact expert reuse, and perfect overlap within each routed layer are optimistic. Attention KV reads, activation traffic, arithmetic, metadata, host work and inter-step matrix caching are outside this calculation. [Inputs and implementation](weight_ceiling.py) · [Source weight extents](../device-read-bandwidth/weight-footprint.json)

| Bandwidth-only scenario at measured host copy speed | Solo | Four-user aggregate |
|---|---:|---:|
| Wait for each layer's routes before fetching missing weights | 50.7 tok/s | 117.2 tok/s |
| Permit perfect weight transfer overlap across layers | 75.1 tok/s | 146.3 tok/s |

Solo uses the actual upload bytes from four captured shortlist grants and the current slot placement. C4 uses ideal warm retention with 765 slots and reports the median of the 33 correlated offsets. At encoded PCIe line rate, the two scenarios give 54.8 and 82.7 solo, and 128.0 and 163.7 aggregate. These are bandwidth targets for short decode. The higher values require a schedule that can fetch the right expert before the ordinary demand point. The expanded-layout calculation independently reproduces the 426-slot published synchronous control and reconciles all 33 finite-capacity miss counts. [Per-window prices and assumptions](weight-ceiling.json)
