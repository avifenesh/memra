# Registered checkpoint transfers on Inkling 2 Small

Memra's verified short-context decode on the sponsored RTX PRO 6000 reached 17.105 pooled tok/s for one user and 29.771–30.421 aggregate tok/s for four Layby clients. Median TTFT was 1.94–1.95 s and 3.69–3.72 s respectively. The checkpoint is the fixed Mel EXL3 3.17 bpw revision `16555f40a5860090da898f1bafec667a271fc402`, with Q8 keys and Q8 values. These runs used short occupied contexts and allowed a 262,144-token context on the largest slot. [Solo client receipts](../c1-q8-segmented-projections/original-client-check.json) · [Four-client receipts](../c4-q8-joint-resident/grouped-resident_first-verified.json)

## Short-context bandwidth targets

The sponsored card measured 1,534.0 GB/s in a device-memory streaming read and 56.09 GB/s on registered host copies. The calculation uses the checkpoint's actual packed matrices, emitted logits and expert weights. The four solo steps use recorded per-layer uploads from the qualified build. The C4 calculation uses 30 decode steps from each of 33 offsets across four archived conversations. For each real placement it grants the cache perfect future routing knowledge and an ideal warm start. [Reproducible calculation](bandwidth_target.py) · [Measurements, assumptions and all scenarios](bandwidth-target.json)

| Workload | Cache configuration | Tok/s with transfers after each layer routes | Tok/s with ideal overlap across layers |
| --- | --- | ---: | ---: |
| Solo, four live markers | Qualified setup and observed transfers | 50.0 | 74.6 |
| C4, historical route replay | Qualified 426 mutable slots | 93.7 | 110.9 |
| C4, historical route replay | Expanded 765 mutable slots | 116.1 | 146.1 |
| C4, historical route replay | 680 fixed experts moved, 1,106 mutable slots | 129.2 | 174.8 |

These are weight-bandwidth scenarios. They omit KV traffic, host scheduling, disk stalls, kernel arithmetic and launch overhead. The upper column also removes cross-layer routing dependencies. For the *current executable* the two marked C4 steps averaged 54.04 ms of GPU kernels, and the late serving steps uploaded 2.827 GB per four-token step. A 40 ms target for 100 aggregate needs about 14 ms less kernel time and at least 583 MB less mean upload traffic at the observed link rate, even under ideal overlap. [Paired trace and serving budget](../c4-q8-joint-resident/paired-budget.json)

## Direct transfer trial

The qualified resident-first path spent 36.15–38.73 ms packing 2.009 GB of temporary experts per late C4 step. GPU idle intervals immediately before pinned weight copies totaled 32.02 and 50.12 ms at the two trace markers. The host preparation timer can overlap with the GPU intervals. [Exposed idle and CPU packing](exposed.json)

Native commit `2dfc4caf2884e762cecc466be01a63a0ec860119` adds the opt-in `overlap_gather_registered_resident_first` request. It directly transfers registered source spans for temporary banks, compacts the remaining bytes in staging and preserves the winning grouped retained and resident-first scheduling. The release passed 84 engine and 12 request-protocol tests in the offline Linux build. Six hardware-dependent engine tests were skipped there. [Native diff](native.patch) · [Build and tests](cache-build.json)

Four disjoint prompt histories supplied the training routes. Four independent held-out decode histories supplied the offset replay. On a 32 GiB budget the map selects 2,704 RAM-backed experts in 4,406 regions. These experts covered 48.33–52.73% of held-out temporary bytes, including 1.037 GB per synchronous step. The historical fixture's 63 per-grant records differ from the live winner's routes. The direct path still uploads the same weights over PCIe. [Geometry and selection](registration-map.json) · [Calibration and held-out coverage](calibration.json)

Sponsored job `ce137b1c` compares both paths in one model load with alternating crossover order, original Layby client timestamps, late worker CPU counters, two marked CUDA steps per arm, natural answers and 28 FP32 logit vectors. First-registration time and locked bytes are recorded before the timed rounds. The package uses 32 GiB and the corrected worker observer. Serving throughput, TTFT and quality for this change are pending. [GPU submission](job.json) · [Sponsor package verification](guest-verification.json)

## Four-client DMA submissions

The native temporary-bank replay used the qualified 32 GiB page map, the original checkpoint extents, 443 file-overlay experts and the actual order of each bank's uploads. It reproduced the frozen decayed cache classification and all 63 synchronous gathered byte counts. During the last 30 synchronous steps, a mean of 52 whole-bank copies became 217 direct or staged copies. Direct copies bypassed 1.037 GB of host packing per step while preserving every transfer byte and destination offset. [Native bank replay](bank_uploads.rs) · [Calculation](price_bank_transfers.py) · [All offsets and input hashes](bank-transfers.json)

At the two packing rates measured on the qualified engine, that volume represents 18.66–20.00 ms of CPU preparation. The sponsor’s 8-to-16-copy microbenchmark prices the additional submissions at 0.245 ms. Applying the much slower average host API duration from the two live serving traces gives 2.96–3.68 ms. Those API durations also include pageable metadata and waits. Rearranging destinations to minimize the command count would save at most 0.017 ms in the microbenchmark sensitivity. The running 32 GiB crossover measures how much preparation actually affects client time.

## Occupied context and expert capacity

The primary session lends unused full-attention KV pages to expert slots. As its Q8 history grows, the native tier planner reclaims those pages. Four Layby sessions share weights, while each session owns its KV history. The calculation uses the same checkpoint with one primary slot admitted for 262,144 positions and three peers admitted for 820 each. At 256 positions each, it reproduces all 99 earlier C4 weight-only route and layout scenarios before adding KV traffic. At deeper positions each peer occupies its full 820. [Geometry and tier calculation](occupied_context.py) · [All depths, inputs and route ranges](occupied-context.json)

| Primary occupied positions | Qualified reusable slots | 680-donor reusable slots | Qualified C4 bandwidth estimate | 680-donor C4 bandwidth estimate |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 426 | 1,106 | 93.6 tok/s | 128.9 tok/s |
| 65,536 | 349 | 1,029 | 83.6 tok/s | 119.6 tok/s |
| 131,072 | 256 | 936 | 73.6 tok/s | 110.9 tok/s |
| 262,144 | 77 | 757 | 54.0 tok/s | 96.7 tok/s |

These medians hold the archived generated routes fixed, assume an ideally warm cache with future routing knowledge, allow perfect within-layer overlap and read each distinct packed weight and KV word once. At full primary capacity the 680-donor replay crosses 100 aggregate on some offsets and falls to 90.6 on others. For one user at full primary capacity the median is 38.3 tok/s on the qualified placement and 58.8 on the 680-donor placement across four individual trajectories. Actual deep routes, attention arithmetic and kernel times can materially change serving performance.

At full occupancy, four clients require 4.909 GB of unique Q8 reads per step across eight global and forty sliding-window layers. A single pass at the measured device read rate costs 3.20 ms. The qualified joint attention scratch can hold 262,144 summed global positions. With all three peers at 820 positions it fits through primary occupancy 259,684. At full capacity the global joint path would need an extra 944,640 bytes, and the existing engine selects serial attention for those eight layers. [Qualified operator image verification](../occupied-q8-operator/image-proof.json) · [Sponsored occupied-attention trial](../occupied-q8-operator/job.json)
