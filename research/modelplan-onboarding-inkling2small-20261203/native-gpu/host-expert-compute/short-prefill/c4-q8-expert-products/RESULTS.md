# Expert products during four-user decode

On the qualified pinned-upload configuration, Memra made three independent expert-product launches for every routed tile. The first executes the gate projection, the second executes the up projection, and the third executes the down projection after SwiGLU. The trace contains that ordering in all 48 physical layers at every measured position. The summed intervals match the kernel summary for each of the six control and candidate windows. [Attribution method](attribute_products.py) · [Per-layer GPU times](product-costs.json)

| Pinned grant | Routed tiles | Product launches | Gate | Up | Down |
|---|---:|---:|---:|---:|---:|
| 34 | 81 | 243 | 7.04 ms | 7.00 ms | 6.78 ms |
| 35 | 90 | 270 | 7.23 ms | 7.18 ms | 6.90 ms |
| 36 | 91 | 273 | 7.23 ms | 7.21 ms | 6.97 ms |

Across those three grants, the eight most expensive layers accounted for 18.5% of expert-product kernel time. The frozen four-user routing replay selected 32 experts per layer across all four users and averaged 24.73 distinct experts. Counting each selected expert’s packed weights once per user gives 19.43 GB per step. Counting each distinct expert once gives 15.00 GB. These are weight-payload estimates. Actual reuse depends on which selections land together in the native tile. [Measured expert sharing](../c4-q8-scaling/expert-sharing.json) · [Physical weight sizes](../device-read-bandwidth/weight-footprint.json)

The native serving change exposes the existing grouped expert-product and fused gate/up kernels on the joint decode wave. The existing per-request fields select the kernels after the wave initializes its expert schedule. The prior calls continue to use separate products. Four real Layby clients compare separate against fused, separate against grouped, and grouped against grouped with fusion. Each comparison uses both timing orders on one model load with the same pure Mel 3.17 bpw checkpoint, Q8 keys and values, six BF16 dispatch rules and pinned retained uploads. [Native patch](native.patch) · [Serving driver](focused_serving.py)

The trial checks 28 full-vocabulary FP32 outputs per setting against the archived Q8 baseline, tracks low-confidence positions, grades four natural answers against the same-model OpenRouter reference and compares every 64-token HTTP sequence. Eight later CUPTI markers collect individual product launch geometry, register counts, GPU kernel time, upload bytes and time between tokens. The CPU protocol covered 360 late full-width grants and detected a deliberately changed low-confidence output, changed natural answer, incorrect expert payload and incorrect kernel timing. End-to-end candidate throughput and quality await sponsored GPU execution. [CPU protocol](protocol-check.json) · [Sponsored job](job.json)

## Where the four-user step waits

Across 48 layers, the intervals from the router’s completion to the layer’s final expert product consumed 150–166 ms of each traced pinned step. Those intervals contained 64.0–68.7 ms of host-to-device copies outside any kernel and 63.5–74.2 ms with no recorded kernel or copy active. Less than 1 ms of host-to-device transfer overlapped a kernel. The trace identifies where the GPU waits. Individual CPU operations need their own timestamps to assign a cause. These instrumented step times are separate from the uninstrumented HTTP benchmark. [GPU timeline](route-timeline.json) · [Interval accounting](route_timeline.py)

The other major opportunity is Q8 attention. At the same three grants, the GPU executed 192 scores and 192 folds in sequence across four users, costing 14.03–14.20 ms. Scheduling the scores together and the folds together at their observed per-user durations would cost 4.10–4.15 ms. The native joint path would issue 96 launches when all 48 layers qualify. The largest sampled full-attention score buffer needs 360,576 bytes of the 100,663,296-byte allocation. Actual joint-kernel durations and long-context geometry require independent measurement. [C4 attention budget](../ragged-attention/serving/c4-trace-budget.json) · [Ordered trace replay](../ragged-attention/serving/c4_budget.py)
