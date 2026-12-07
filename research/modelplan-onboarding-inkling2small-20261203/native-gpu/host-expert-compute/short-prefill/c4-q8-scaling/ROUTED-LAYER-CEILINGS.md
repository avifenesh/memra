# Decode limits on the measured expert routes

The solo shortlist and four-user pinned traces cover seven grants on the sponsored RTX PRO 6000. Their 336 routed layers account for 12.703 GB of expert weights. Every attributed H2D call and byte reconciles to Memra's native counters. Two additional four-user grants measure the eight-projection configuration with pageable retained uploads. [Trace inputs, per-layer calculations and conditional ceilings](routed-layer-ceilings.json)

| Conditional decode ceiling in tok/s | Solo shortlist | Four users, six projections and pinned uploads | Four users, eight projections and pageable retained uploads |
|---|---:|---:|---:|
| Current kernel and weight-copy durations | 20.43 | 32.75 aggregate | 32.54 aggregate |
| All weight copies at measured registered bandwidth, 56.09 GB/s | 25.83 | 35.45 aggregate | 40.19 aggregate |
| All weight copies at encoded PCIe line rate, 63.02 GB/s | 26.84 | 37.52 aggregate | 42.81 aggregate |
| Current kernels alone, with all weight movement free | 32.61 | 51.83 aggregate | 61.44 aggregate |

For each layer, the interval begins when its selected expert IDs reach the host and ends at its final expert rank reduction. The calculation gives the layer perfect overlap between its weight copies and all kernels in that interval. It adds the remaining serial kernels and removes idle time, CPU work and metadata transfers. The ceiling is tokens per step divided by the mean of the priced step times. It applies to these sampled routes and this demand-loading schedule. Changes to expert residency, prediction, concurrent execution or kernel durations require repricing. [Calculation](route_budget.py) · [Measured bandwidth and link](measured-limits.json)

Outside the routed intervals, solo kernels consumed 23.22 ms per step. The pinned four-user engine spent 54.26 ms there, including 13.43 ms in generic BF16 matrix multiplication, 11.12 ms in its largest shared-row projection kernel and 14.09 ms in Q8 attention scores and folding. The pageable eight-projection engine reduced outside kernel time to 42.36 ms on its two measured steps. At four users, 100 aggregate tok/s allows 40 ms for the whole step. The eight-projection configuration still exceeds that budget before its routed kernels and weights enter the calculation. [Kernel timings by symbol](routed-layer-ceilings.json) · [Eight-projection serving result](../c4-q8-residual-projections/RESULTS.md)
