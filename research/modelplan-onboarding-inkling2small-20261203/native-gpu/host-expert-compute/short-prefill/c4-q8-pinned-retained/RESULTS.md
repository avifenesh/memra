# Retained expert uploads on the RTX PRO 6000

The qualified Memra configuration serves four simultaneous Layby users at 21.12–21.57 aggregate decode tok/s on the short-prompt workload. Solo decode reached 15.11–15.14 tok/s. Both use the pure Mel 3.17 bpw checkpoint with Q8 keys and values. [Serving measurements](../c4-q8-projections/RESULTS.md)

Four-user decode currently uploads 2.925 GB of expert weights for each step that emits four tokens. At the measured 56.09 GB/s registered-host copy rate, those bytes alone take 52.16 ms. A 100 tok/s target allows 40 ms per step, which leaves a 0.682 GB gap even if every other operation fits under the copy. Solo decode moves 0.672–0.891 GB per token on the four measured histories, or 11.99–15.88 ms at that rate. A 40 tok/s solo target allows 25 ms. These estimates use measured routes and copy bandwidth. [Physical budgets](../c4-q8-scaling/measured-limits.json)

At two matched four-user steps, 1.73–1.77 GB came from pageable memory at 31.48–31.57 GB/s. Pinned uploads reached 56.67–56.71 GB/s. Moving the pageable bytes at the pinned rate would save 24.49–24.91 ms of copy time before CPU preparation and synchronization. [CUDA transfer measurements](../c4-q8-projections/transfer-costs.json)

The candidate packs each eligible retained expert into an event-fenced pinned buffer. The paired serving trial holds the checkpoint, Q8 KV, expert retention policy, deferred upload schedule and six matrix dispatch rules fixed. It measures actual CPU packing and wait time, CUDA copy calls and bytes by source, throughput, TTFT and output agreement. [Source patch](native.patch) · [Build and test receipt](cache-build.json) · [Serving protocol](focused_serving.py)

On the Linux development CPU, the production gather routine reproduced all 855 copied fields from 95 real experts. Seven timed sweeps covered 1.238 GB each. Median packing bandwidth was 17.29 GB/s with one worker, 29.14 GB/s with four and 34.00 GB/s with eight. The destination in this CPU probe was ordinary host memory. [Physical input validation and timings](gather-physical.json)

A byte-bounded host cache of packed retained experts saved zero repacking with up to 2 GiB on all 33 frozen route windows. At 4 GiB, the median byte savings were 5.53%. At 8 GiB they were 18.51%. The replay starts each window empty and warms it for 33 steps before measuring the next 30. It covers correlated offsets from four prompts. A packed host-cache hit still requires sending the expert to the GPU. [Route reuse report](packed-reuse.json)
