# Grouped packing of retained experts at four users

On the verified pinned Memra configuration, the two uninstrumented Layby bursts averaged 71.43 pinned retained fills across 25.63 layers per four-token grant. Their 885 MB of retained weights took 18.04 and 20.46 ms to pack. In two independent four-worker CPU tests on 95 real experts, grouping adjacent same-layer fills raised median packing bandwidth from 26.54–26.57 GB/s to 29.76–29.93 GB/s. The CPU tests used ordinary host memory. [Serving measurements](../c4-q8-pinned-retained/c4-transfer.json) · [Physical CPU repeat](../c4-q8-pinned-retained/grouped-gather-repeat.json)

The native driver now packs several exact-route retained experts from one layer in one CPU worker-pool submission, up to 64 MiB. It preserves individual GPU destinations and submits each copy on the existing upload stream. One completion event protects the pinned buffer until the last member finishes. If a submission fails before the event is recorded, the buffer drains its owning stream before reuse. The optional transfer mode reports actual CPU pack submissions alongside expert fills, transferred bytes, pack time and wait time. [Native change and targeted DMA test](native.patch)

Four simultaneous Layby clients measure three paired crossovers on one GPU model load. Each crossover uses two warmups and four timed bursts, ending with the reverse order. First the trial adds the two qualified projection shapes to the best measured pinned configuration. Next it switches from per-expert to grouped host packing. Last it enables joint Q8 attention on the grouped configuration. It captures exact-route and upload counters, two CUDA positions per arm, late aggregate and per-user throughput, full-request throughput, TTFT, 28 FP32 heads and four natural responses. The Linux CPU protocol used actual loopback HTTP/SSE and rejected a changed uncertain logit, a changed natural answer, wrong work and incorrect attention launches. GPU execution starts with a partial-DMA and slot-reuse test. [Serving driver](focused_serving.py) · [CPU protocol](protocol-check.json) · [Sponsored job](job.json)

## Pageable copies still on the compute stream

The published pinned baseline had 639–799 MB of expert payload per marked grant outside its retained and transient pinned uploads. All pageable copies ran on the compute stream with zero measured kernel overlap. More than 99.99% of their bytes arrived between a layer’s router completion and its first expert product. Only 153,616 bytes per grant lay outside the expert-weight byte accounting. [Per-layer CUDA trace replay](pageable-fallback.json) · [Measurement code](pageable_fallback.py)

| Grant | Pageable GB | Pageable copy time | Time at the sampled pinned rate | Copy time available for extra staging |
|---|---:|---:|---:|---:|
| 34 | 0.799 | 26.18 ms | 14.11 ms | 12.07 ms |
| 35 | 0.663 | 21.76 ms | 11.71 ms | 10.05 ms |
| 36 | 0.639 | 20.99 ms | 11.29 ms | 9.70 ms |

At these three grants, a serial repack followed by DMA needs 65.9–66.2 GB/s of CPU packing bandwidth to break even on the additional pageable weights under the measured rate substitution. Effective retained packing bandwidth in the two uninstrumented bursts was 43.3 and 49.1 GB/s. The next transfer experiment should measure bypassing the repack or starting it early enough to overlap other work. [Paired serving and host counters](../c4-q8-pinned-retained/c4-transfer.json)

The existing expert-registration map was selected on eight independent calibration prompts. Replaying Memra’s actual retained-slot and two-bank planners on 33 offset combinations of the four archived Q8 routes identified a median 746 MB of fallback payload per grant. The existing 8 GiB map covered 4.0% of that payload by expert id. The 32 GiB and 64 GiB maps covered 32.6% and 63.5%. These are median fractions across correlated route replays. A targeted registration experiment needs its own address and page-budget validation on the current checkpoint backing. [Registration coverage](registration-coverage.json) · [Native planner replay](deferred_masks.rs) · [Calibration map](../retained-transfer/divergence/prompt-profile/wide-registration-map.json)
