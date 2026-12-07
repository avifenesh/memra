# Expert reuse and gate/up fusion on the four-user serving winner

The signed Memra executable `77cad59f7cc8f6d07eb4ccd37b1fa461d9ac584d` serves Inkling 2 Small Mel EXL3 3.17 bpw with Q8 keys and values. On the qualified four-user workload it delivered 29.771 and 30.421 aggregate decode tok/s, with median TTFT of 3.716 and 3.689 seconds across the two orders. The single-user winner delivered 17.105 pooled tok/s with 1.94–1.95 seconds median TTFT.

The paired trial retains the four clients, checkpoint, fixed residency, eight projection rules, decayed router shortlist and resident-first uploads. The candidate groups rows routed to the same expert across clients and fuses the gate and up projections. Each client keeps its own tokens and KV state. Alternating both orders within the same model load gives original Layby timestamps, host preparation counters and CUDA kernel events. The quality checks include 28 FP32 heads, ten uncertain heads and four natural continuations. The protocol was exercised on six wire requests, 120 synthetic paired grants and 576 archived physical-layer samples. Sponsored job `e548c7b9` was submitted with the existing qualified binary. [Guest preflight](guest-check.json) · [Job receipt](job.json)

On an earlier configuration, sharing products and fusing gate/up saved time in the expert kernels. Applying its observed per-layer ratios to the two qualified CUDA windows predicts 3.894 and 3.063 ms of kernel savings. Perfect layer-local overlap with the measured PCIe link exposes just 0.818 and 0.106 ms of those savings. The paired serving trial measures whether host preparation, launches and imperfect overlap change the outcome. [Layer calculations](layer-forecast.json)

## Performance targets from qualified traces

The following inverse calculation holds the routes from four single-user and two four-user measured grants fixed. It gives every GPU kernel a hypothetical 2× speedup, then calculates the least host expert traffic that would still need to disappear. It removes bytes from copy-limited layers first, uses the measured 56.09 GB/s link, and verifies that each sampled grant fits its budget after the modeled removals. Real placement moves whole expert banks, and host preparation also consumes time. [Reproducible calculation](target_costs.py) · [Per-grant results](target-costs.json)

| Users | Target decode tok/s | Step budget | Mean minimum targeted host traffic to avoid per step with 2× faster kernels |
|---:|---:|---:|---:|
| 1 | 40 | 25.00 ms | 0.059 GB |
| 4 | 100 aggregate | 40.00 ms | 1.817 GB |
| 1 | 83.06 | 12.04 ms | At least one measured grant exceeds the budget on kernels alone |
| 4 | 128.93 aggregate | 31.02 ms | 2.320 GB |

The two higher targets come from the 680-donor, ideally warm, 256-position bandwidth model. A uniform 2.20× kernel speedup is the minimum for all four solo grants to fit the 83.06 tok/s target even with free transfers. These are feasibility calculations on the qualified serving traces. Actual gains require measured client results on the candidate placement. [Occupied-context bandwidth model](../c4-q8-registered-resident/occupied-context.json)
