# Four-user Inkling decode on the sponsored RTX PRO 6000

The fixed Mel EXL3 3.17 bpw checkpoint uses Q8 keys and values. The four-client Layby control reaches 27.95 and 28.16 aggregate continuation tok/s with 3.920 and 3.908 s median TTFT. The first session reserves 262,144 positions. The measured workload has 795 prompt tokens across four users and 64 output tokens each. [Control limits and client metrics](../c4-q8-joint-shortlist/qualified-limits.json)

The card sustained 1,534 GB/s on a sequential read test. A solo step uses 4.857 GB of expert weights and about 8.799 GB of shared matrices and output-head weights. One ideal VRAM scan of those weights would take 8.90 ms. At four users the corresponding scan spans 8.90–18.40 ms depending on expert sharing. These figures price device reads alone. The live route capture will establish where the four actual users fall in that range. [Device-read calculation](weight_read_budget.py) · [Weight and hardware receipts](weight-read.json)

## Cost of preserving layer ordering

Two profiled decode steps moved 2.944 and 3.427 GB of experts. Using measured pinned throughput of 56.086 GB/s and allowing each layer to overlap its own transfer and routed kernels fully gives 45.26 aggregate tok/s across these windows. Reaching 100 aggregate requires 40 ms per four-token step. With current bytes and current kernel durations, cross-layer scheduling alone still encounters 53.46 and 54.19 ms of serial kernel execution. [Per-layer trace](../c4-q8-joint-shortlist/joint-ceiling.json)

The table gives the minimum expert traffic that must leave each profiled step to reach 100 aggregate while preserving the current layer ordering. It assumes an equal reduction in all kernel durations, ideal per-layer overlap, zero CPU submission cost and the freedom to remove any exposed byte. Exact whole-expert residency can cost more. The two columns correspond to different routing decisions on the same four prompts. [Reproducible calculation](traffic_frontier.py) · [Full target grid](traffic-frontier.json)

| Kernel time saved | Position 34 | Position 36 |
|---:|---:|---:|
| 25% | GPU alone exceeds 40 ms | GPU alone exceeds 40 ms |
| 30% | 1.950 GB | 2.391 GB |
| 40% | 1.768 GB | 2.219 GB |
| 50% | 1.586 GB | 2.046 GB |

## Batching convolutions and head operations

Each of the two traced four-user steps ran 768 short convolutions and 768 head clipping or normalization kernels. The eight operations per layer took 5.009 and 5.012 ms in total. Computing all four rows together requires 384 launches across 48 layers, removing 1,152 launches per step. If a grouped kernel takes as long as its slowest constituent row, the device time saved would be 3.66 ms per step. The hardware measurements still need to establish the duration of each grouped kernel and the effect on HTTP throughput. [Trace budget](trace-budget.json) · [Native change](native.patch)

The native option reuses the ragged Q8 decode eligibility checks. Each session supplies an independent position and convolution history. The scalar path handles ineligible requests, prefix saving and prefill. A GPU operand check compares 12 head cases and 144 convolution cases against CUDA launchers compiled from the immediate prior revision. The serving trial uses one loaded checkpoint, two warm-ups and two paired request orders. It checks four natural answers and 28 logit heads, records per-user HTTP events, and uses CUDA activities to verify launch counts and timing at two positions. [Operator check](gpu_check.py) · [Serving trial](focused_serving.py) · [Request and accounting checks](protocol-check.json)

Native commit `e5e9e0fa4e4e5ee4ecf8d903e78cd123e10de09d` built for SM120a on the Linux CPU. The engine suite passed 86 tests and skipped seven. The request protocol suite passed all 12 tests. Sponsored job `b33f8bd0` has the numerical checks and full serving crossover under the same GPU lease. Its end-to-end gain is pending. [Build receipt](cache-build.json) · [GPU submission](job.json)
