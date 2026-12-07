# Decode limits on the qualified Inkling 2 Small workload

The fixed pure Mel EXL3 3.17 bpw checkpoint uses Q8 keys and values. HTTP timings cover four short prompts with 64 output tokens each. Memra and Layby used a primary session configured for 262,144 positions. The timed interval spans the last 30 output tokens. [Reproducible calculations](price.py) · [Input digests and results](late-budget.json)

| Measured or modeled quantity | One user | Four concurrent users |
|---|---:|---:|
| Qualified output rate | 15.59–15.68 tok/s | 25.83–25.86 aggregate tok/s |
| Median TTFT | 1.95–1.97 s | 3.89 s |
| Milestone output rate | 40 tok/s | 100 aggregate tok/s |
| Time available per decode step at the milestone | 25 ms | 40 ms |
| Measured GPU kernel time per sampled step | 30.66 ms | 56.38 ms |
| Mean expert bytes uploaded per late step | 0.731 GB | 2.925 GB |
| Time for those bytes at the measured 56.09 GB/s pinned-copy rate | 13.02 ms | 52.16 ms |
| Modeled rate with perfect within-layer overlap at 56.09 GB/s and current kernel durations | 25.83 tok/s | 43.93 aggregate tok/s |

The copy and kernel times can overlap. The layer calculation gives each routed layer perfect overlap and charges its remaining serial kernels. The GPU timings cover four sampled solo positions and two four-user positions. These traces establish what the current schedule would permit under the stated assumptions. They leave the maximum under a different execution schedule open. [Solo trace](../c4-q8-scaling/routed-layer-ceilings.json) · [Four-user trace](../c4-q8-grouped-retained/joint-ceiling.json)

At one user, the current serial GPU kernels exceed 25 ms by 5.66 ms even with free transfers. The selected attention-input and expert-router kernels project a 3.04 ms reduction on the same shapes. That leaves 2.62 ms of GPU time over budget before charging exposed host work. The production trial measures the cumulative native build through Layby. [Operator selection](../c1-q8-gemv/scalar-selection.json) · [Serving experiment](../c1-q8-solo-projections/RESULTS.md)

At four users, 40 ms of continuous DMA at the measured pinned rate can move 2.243 GB. The qualified routes exceed that by 682 MB per step, or 23.3% of uploaded expert bytes. Even the encoded link rate requires cutting about 405 MB. Cutting host packing time can improve delivery immediately. Reaching the milestone also requires changing expert traffic or where the expert computation runs, and reducing serialized GPU work. [C4 arrivals](../c4-q8-grouped-retained/grouped-joint-verified.json) · [Link measurement](../c4-q8-scaling/measured-limits.json)
