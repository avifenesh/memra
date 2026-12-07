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
