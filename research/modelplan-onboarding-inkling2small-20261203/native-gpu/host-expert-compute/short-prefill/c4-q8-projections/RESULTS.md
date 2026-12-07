# Inkling 2 Small on one RTX PRO 6000

Memra served four simultaneous Layby clients at **21.12–21.57 aggregate decode tok/s** using six shape-specific BF16 dispatch rules. Both arms used the pure Mel EXL3 3.17 bpw checkpoint at `16555f40a5860090da898f1bafec667a271fc402`, Q8 keys and values, identical expert placement, and one loaded native binary. The four requests contained 795 total prompt tokens and generated 64 tokens each. The primary context slot reserved 262,144 positions. These timings cover short prompts.

| Configuration | Late decode, aggregate tok/s | Late decode, median tok/s per user | Median TTFT | Full request, aggregate tok/s |
|---|---:|---:|---:|---:|
| Default dispatch | 9.608 / 9.617 | 2.402 / 2.404 | 3.649 / 3.579 s | 8.978 / 9.003 |
| Six projection shapes | 21.565 / 21.117 | 5.392 / 5.280 | 3.721 / 3.605 s | 18.243 / 18.223 |

The timed order was default, six shapes, six shapes, default. The two pairs measured 2.244× and 2.196× faster decode and 2.032× and 2.024× faster full requests. Median TTFT increased 72 ms and 26 ms. Every one of the 60 matched late grants ran faster with the same expert work. Both arms transferred 2.925 GB of expert weights per four output tokens.

All 28 forced full-vocabulary FP32 outputs matched byte-for-byte, including all 10 where the control assigned its top token a probability of 0.9 or less. All four 64-token HTTP sequences and all four natural-answer paths matched. The held-out task panel scored 3/4 for both Memra configurations and the archived OpenRouter reference. One natural generation reached the configured limit. The same-workload solo control from the preceding study measured 15.11–15.14 tok/s and 1.96 s median TTFT. The six rules apply at four rows.

## Where the time goes

Two post-timing CUDA traces captured positions 34 and 36. The six-shape dispatch saved 231.49 and 230.96 ms of GPU kernel time relative to default with the same recorded expert counters. Timing in the table above comes from the client with activity tracing disabled.

| Six-shape trace | Position 34 | Position 36 |
|---|---:|---:|
| Marked step duration | 201.96 ms | 213.35 ms |
| Active GPU kernels | 78.23 ms | 79.38 ms |
| Active host-to-device copies | 77.53 ms | 83.42 ms |
| Simultaneous kernels and host copies | 1.54 ms | 1.56 ms |
| GPU with no recorded kernel or copy | 47.70 ms | 52.06 ms |
| Routed expert intervals across 48 layers | 141.27 ms | 152.45 ms |

The compute stream moved 1.77 and 1.73 GB from pageable host memory at 31.57 and 31.48 GB/s with zero kernel overlap. The upload stream moved 1.22 and 1.62 GB from pinned memory at 56.71 and 56.67 GB/s. Expert intervals contained 42.30 and 46.84 ms of device idle time. Ideal rearrangement of existing kernels and copies *within those same expert intervals* offers at most 21.29 and 22.11 ms of extra overlap. Delivering the pageable bytes at the observed pinned rate would reduce their copy-active time by 24.91 and 24.49 ms before paying any new staging costs. These scenarios can overlap with each other.

The next serving crossover holds the six-shape dispatch fixed and moves eligible retained expert fills to the upload stream. It measures actual transfer disposition, wall-clock throughput, TTFT and quality. The independent retention trial changes which expert weights get transferred.

The source receipt and native counters are in [c4-cold-router.json](c4-cold-router.json). Per-layer CUDA intervals are in [expert-windows.json](expert-windows.json), with source verification in [expert-window-source.json](expert-window-source.json). The overlap and bandwidth calculations are in [transfer-costs.json](transfer-costs.json).
