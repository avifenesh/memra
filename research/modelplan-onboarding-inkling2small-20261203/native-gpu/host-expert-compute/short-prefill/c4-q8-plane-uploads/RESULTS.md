# Overlapping expert transfers with gate and up projections

In three captured four-user decode steps, postponing the down-projection transfer for the final contiguous expert bank could hide 2.14, 2.76 and 2.74 ms respectively. Charging 10 µs for each extra handoff reduces those estimates to 1.88, 2.45 and 2.40 ms. This covers 26, 31 and 34 transfers of multiple experts, each to a shared staging bank. Memra also stores some individual experts in fixed GPU slots. Those transfers would need a different destination layout or a scatter operation to exploit the same technique. [CUDA trace model](trace_budget.py) · [Per-tile costs](trace-budget.json)

The fixed checkpoint is pure Mel EXL3 3.17 bpw at `16555f40a5860090da898f1bafec667a271fc402`. All 18,432 experts have three equally sized matrices. Each matrix has a trellis and two scale arrays. The first 40 layers use 3,995,136 bytes per matrix, and the last eight use 5,322,240. The checkpoint places the down projection between the other two in its sorted trellis fields. The new packer gives all gate and up fields a contiguous prefix and all down fields a contiguous suffix. [Authenticated geometry](plane-geometry.json) · [Packer](pack_planes.rs)

| Native captured path | Steps | Two-stage model across all weight transfers | Further benefit from a third stage |
|---|---:|---:|---:|
| Solo, shortlist router | 4 | 2.93–4.47 ms | 0 ms |
| Four users, pinned retained transfers | 3 | 7.28–8.38 ms | 0.20–0.53 ms |
| Four users, eight projection rules and pageable retained transfers | 2 | 14.02–14.15 ms | 1.04–1.39 ms |

These estimates use the measured duration of each kernel and transfer. The replay reconciles every expert-weight copy and byte in the nine CUDA steps. It holds the last observed weight arrival fixed, charges the preceding tile's output rotation, and permits one copy stream and one compute stream. The broader estimate requires changes to additional transfer paths. Layers with multiple tiles associate a transfer with the next tile to start. Among single-tile pinned layers alone, the estimate was 4.01–5.78 ms. The input traces also include CPU submissions, metadata and reductions whose timings could change under a real implementation. [Trace budget](trace-budget.json)

## Host packing

Four pinned CPU workers on the development host packed 1,238,146,560 bytes from 95 checkpoint experts in 29 groups. We verified all 855 projection fields and the guard bytes around the destination in each layout. Each process ran eight counterbalanced timed sweeps after warm-up. The second process repeated the same inputs. Timings cover production gathering into ordinary host memory. Group membership and plans were available before timing. [Input and timing implementation](pack_planes.rs) · [First run](pack-timing.json) · [Repeat](pack-repeat.json)

| Packing schedule | Median full sweep, runs 1 / 2 | Median paired difference from native, runs 1 / 2 |
|---|---:|---:|
| Native order, one submission per group | 41.34 / 42.07 ms | — |
| Projection order, one submission per group | 41.02 / 41.22 ms | +0.38 / −0.49 ms |
| Projection order, two submissions per group | 43.13 / 44.86 ms | +2.21 / +3.10 ms |
| Projection order, three submissions per group | 43.60 / 49.45 ms | +2.95 / +7.26 ms |

With two CPU submissions the gate/up prefix finished after a cumulative 27.63 / 28.45 ms across the 29 groups. For the first GPU implementation, packing once and splitting only the DMA avoids a second CPU pool dispatch. The CPU sweep and CUDA traces have different inputs and hosts, so they give separate cost estimates. [Paired medians by order](pack-summary.json)

## Sponsored RTX operator

The hardware test covers both checkpoint geometries with one and four active users. Each shape uploads four authentic checkpoint experts. The solo wave executes four routed pairs. The four-user wave executes eight pairs that share physical experts. All arms run the production input rotations, selected MUL1 products, output rotations and softcapped SwiGLU. The operator poisons destination weights and intermediate outputs before each trial. The reference uses expert-major addresses, while the three comparison arms consume projection-major addresses. Every arm must reproduce the gate/up, activation and down buffers byte for byte, including untouched rank destinations. Activations and router weights at the operator input are deterministic fixtures. [Operator](operator.cu) · [Field receipts](operator-fixtures.json) · [Offline build and checks](build.json)

The four arms are native bulk transfer, reordered bulk transfer, two serialized transfers and two transfers with the early compute dependency. Each case uses 16 counterbalanced timed cycles after warm-up. CUDA events measure total latency and the intersection of the final transfer with the gate-to-activation interval. The final eight cycles were held back. The sponsored RTX completed all 256 timed variants. Every arm reproduced the reference output byte for byte. [Runner](run.py) · [GPU report](plane-report.json)

| Expert weights | Users | Expert bytes | First-half median saved vs native bulk | Held-back median saved | Held-back speedup |
|---|---:|---:|---:|---:|---:|
| 3 bit | 1 | 47,941,632 | 0.0706 ms | 0.0691 ms | 1.078× |
| 3 bit | 4 | 47,941,632 | 0.1045 ms | 0.1004 ms | 1.112× |
| 4 bit | 1 | 63,866,880 | 0.0635 ms | 0.0670 ms | 1.058× |
| 4 bit | 4 | 63,866,880 | 0.0937 ms | 0.0932 ms | 1.080× |

All eight held-back cycles beat native bulk in each case. Reordered bulk and serialized copies were slower on the median in both halves of all four cases. The checkpoint supplies both expert widths. Serving integration needs to preserve the skip path for already-resident fields and reuse pinned storage across the two copies. The operator interval ends after the down projection. Host packing, routing, KV and client latencies require the full-model trial. [Paired results](gpu-verification.json) · [Independent calculation](verify_gpu.py)
