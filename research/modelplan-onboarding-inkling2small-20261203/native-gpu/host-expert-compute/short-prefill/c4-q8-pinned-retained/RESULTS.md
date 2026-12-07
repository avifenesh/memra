# Retained expert uploads on the RTX PRO 6000

The qualified Memra configuration serves four simultaneous Layby users at 21.12–21.57 aggregate decode tok/s on the short-prompt workload. Solo decode reached 15.11–15.14 tok/s. Both use the pure Mel 3.17 bpw checkpoint with Q8 keys and values. [Serving measurements](../c4-q8-projections/RESULTS.md)

Four-user decode currently uploads 2.925 GB of expert weights for each step that emits four tokens. At the measured 56.09 GB/s registered-host copy rate, those bytes alone take 52.16 ms. A 100 tok/s target allows 40 ms per step, which leaves a 0.682 GB gap even if every other operation fits under the copy. Solo decode moves 0.672–0.891 GB per token on the four measured histories, or 11.99–15.88 ms at that rate. A 40 tok/s solo target allows 25 ms. These estimates use measured routes and copy bandwidth. [Physical budgets](../c4-q8-scaling/measured-limits.json)

At two matched four-user steps, 1.73–1.77 GB came from pageable memory at 31.48–31.57 GB/s. Pinned uploads reached 56.67–56.71 GB/s. Moving the pageable bytes at the pinned rate would save 24.49–24.91 ms of copy time before CPU preparation and synchronization. [CUDA transfer measurements](../c4-q8-projections/transfer-costs.json)

The candidate packs each eligible retained expert into an event-fenced pinned buffer. The paired serving trial holds the checkpoint, Q8 KV, expert retention policy, deferred upload schedule and six matrix dispatch rules fixed. It measures actual CPU packing and wait time, CUDA copy calls and bytes by source, throughput, TTFT and output agreement. [Source patch](native.patch) · [Build and test receipt](cache-build.json) · [Serving protocol](focused_serving.py)

On the Linux development CPU, the production gather routine reproduced all 855 copied fields from 95 real experts. Seven timed sweeps covered 1.238 GB each. Median packing bandwidth was 17.29 GB/s with one worker, 29.14 GB/s with four and 34.00 GB/s with eight. The destination in this CPU probe was ordinary host memory. [Physical input validation and timings](gather-physical.json)

A byte-bounded host cache of packed retained experts saved zero repacking with up to 2 GiB on all 33 frozen route windows. At 4 GiB, the median byte savings were 5.53%. At 8 GiB they were 18.51%. The replay starts each window empty and warms it for 33 steps before measuring the next 30. It covers correlated offsets from four prompts. A packed host-cache hit still requires sending the expert to the GPU. [Route reuse report](packed-reuse.json)

## Four-user serving results

The sponsored RTX completed the paired trial. Four simultaneous Layby clients generated 64 tokens each on every burst. These timings cover short prompts with 262,144 positions reserved for the primary slot. Late throughput covers tokens 35–64. Full-request throughput includes prefill. [Complete receipt](c4-transfer.json) · [Raw HTTP and GPU activity verification](http-verification.json)

| Mode | Late aggregate tok/s | Median tok/s per user | Median TTFT | Full-request aggregate tok/s |
|---|---:|---:|---:|---:|
| Deferred, pageable | 21.64 / 21.82 | 5.41 / 5.45 | 3.692 / 3.744 s | 18.34 / 18.37 |
| Deferred, pinned | 24.15 / 23.29 | 6.04 / 5.82 | 3.632 / 3.634 s | 19.64 / 19.06 |

Pinned uploads improved late throughput by 11.6% and 6.7% in the two orders. Median TTFT fell by 60 and 110 ms. All 28 forced FP32 heads matched the archived Q8 control byte for byte, including 10 where the control’s top probability was at most 0.9. All four HTTP token sequences and all four natural-answer paths matched. Both Memra modes and the archived same-model OpenRouter answers scored 3/4. One local answer reached the output limit. [Serving and QA](c4-transfer.json) · [Archived Q8 heads](../kv-c4-k8v5/kv-serving.json)

At unchanged mean expert traffic of 2.925 GB per four tokens, pinning converted 0.89 GB per grant and brought mean native expert upload calls from 1,208 to 640. Mean host packing cost was 18.04 and 20.46 ms per late grant in the untraced bursts. The four gather workers recorded approximately 7,247–7,452 voluntary context switches per grant, compared with 4,212–4,215 for the matched controls. [Native and CPU counters](c4-transfer.json)

CUPTI verified that 0.975–1.099 GB per marked grant moved from pageable to pinned memory. The device received 624–712 fewer copy submissions and spent 12.9–14.8 ms less on copies. The three instrumented grants took 4.1–12.8 ms longer overall. Host packing took 29.3–33.9 ms at these positions. Benchmark throughput comes from the preceding uninstrumented bursts. [Matched trace and source-byte accounting](c4-transfer.json)

GPU kernels were active for 76.37–77.75 ms in those three pinned grants. Preserving those durations and their execution order would cap the sample at 51.83 aggregate tok/s even with zero transfer and host time. Reaching 100 allows 40 ms per four tokens and requires removing 36.37–37.75 ms from this GPU schedule. Independently, meeting that deadline at the measured registered-host bandwidth requires avoiding at least 0.682 GB of the present 2.925 GB per grant. Changes to the algorithm, expert placement and overlap change these bounds. [GPU activity](c4-transfer.json) · [Transfer budgets](../c4-q8-scaling/measured-limits.json)

On the Linux development CPU, packing up to five same-layer experts in one worker-pool submission reduced 95 submissions to 29 for the same 1.238 GB of verified physical weights. Across two independent runs using four workers, median bandwidth improved from 26.54–26.57 to 29.76–29.93 GB/s. Median voluntary context switches per sweep fell from 444–452 to 145. This test used ordinary host memory and already-known expert groups. A serving implementation must account for pinned-slot lifetime and when each group’s routes become available. [CPU implementation](grouped_gather.rs) · [First run](grouped-gather.json) · [Independent repeat](grouped-gather-repeat.json)
