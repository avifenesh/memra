# Inkling 2 Small at four concurrent Layby users

The selected cache uses Q8 keys and Q5 values in global and sliding-window attention. Both it and the Q8/Q8 control use the same native binary, expert placement and pure Mel EXL3 3.17 bpw checkpoint. The four simultaneous BBEH prompts contain 241, 244, 145 and 165 tokens. Each timed request generates 64 tokens. There is one warm-up and two measured bursts per cache. The runner checks the observed peak of four HTTP clients and collects CPU and GPU-related native counters with the timings.

The configured context limits are 262144, 820, 820 and 820 tokens. The trial measures short prompts. The four same-model OpenRouter reference answers include three correct answers. The RTX run compares complete answers up to a 576-token limit and records 28 teacher-forced logit distributions against the same-build Q8/Q8 control.

The two cache planes occupy 56 bytes per group of 32 elements for K8/V5 and 68 for Q8/Q8, including their two scales. At 262144 tokens the global cache accounts for 3.50 GiB and 4.25 GiB respectively. On-demand allocation makes the actual VRAM use depend on the live context.

`rtx-trials.json` identifies both sponsored jobs and the native build. The serving and isolated attention reports are collected separately. The prior eight-client KV serving job was canceled while waiting for the GPU. Its historical inputs and completed attention measurements remain available.

## Native build for the four-user trial

The pinned RTX executable in `rtx-trials.json` was built from `a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e`. This development branch includes its Rust, C++ and CUDA implementation and the same `Cargo.lock`. The generated environment-variable registry adds 35 entries that the engine already reads. The pinned executable keeps its original build and digest.

Build the Inkling executable for SM120a from the repository root with CUDA 13.1.

```sh
MEMRA_CUDA_ARCH=120a cargo build --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3
```

Set both `MEMRA_INKLING_FULL_KV=k8v5` and `MEMRA_INKLING_WINDOW_KV=k8v5` for the candidate. The runner starts four concurrent Layby clients. CPU expert batch width and gather worker count are independent of client concurrency.

## Four-user expert transfers

On archived Q8 routes for the four selected prompts, the production planner priced a single 795-token prompt grant and 63 four-user decode grants. Expanding the expert cache from 77 to 333 donor slots increased the prompt upload from 80.24 to 83.08 GB. Across 33 overlapping route windows, it reduced late decode uploads by 9.2–12.7%, with a median of 10.4%. All 33 windows showed lower combined prompt and decode traffic. An earlier sponsored C8 trial measured only 0.44–0.45× the 77-slot continuation speed with 333 slots. The four-user timing trial therefore retains the 77-slot layout.

At 77 slots, the native planner finds 0.69–0.98 GB per late four-user decode step that could transfer while already-resident expert ranks execute. The adjacent `c4-deferred-retained` experiment compares immediate and deferred transfers on one loaded K8/V5 model. It waits for the C4 baseline and checks identical forced logits, generated token IDs, actual deferred bytes, TTFT and throughput in both timing orders. The route replay measures transfer opportunities. The crossover measures time.

## Host gather worker count

The Linux CPU test used 12 systematically sampled waves from the 1,345 waves in the four-user joint prompt. Each pass gathered 703,033,344 bytes from the original checkpoint into two alternating host buffers. Every sampled payload matched its SHA-256 before and after timing. Each of the two runs used six balanced orders with no major or minor faults during the timed sweeps.

| Pinned workers | Linux gather throughput, run 1 | Run 2 | Process CPU time per sweep, run 1 |
| ---: | ---: | ---: | ---: |
| 2 | 26.30 GB/s | 26.84 GB/s | 48.7 ms |
| 4 | 30.58 GB/s | 31.21 GB/s | 79.5 ms |
| 8 | 32.62 GB/s | 34.11 GB/s | 121.9 ms |

Eight workers beat four in all 12 paired comparisons. The median paired speedups were 1.068× and 1.112×. The test measured preparation on an Intel Core Ultra 9 275HX with warmed source pages. The sponsored host probe runs after the matched serving bursts against the same 12 payloads in the mounted model and records CPU cost, faults, and throughput. The serving baseline uses four gather workers throughout both timing orders.
