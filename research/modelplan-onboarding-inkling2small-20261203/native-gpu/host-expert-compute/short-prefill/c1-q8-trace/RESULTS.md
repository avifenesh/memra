# Solo decode on the sponsored RTX PRO 6000

Memra and Layby reproduced the four original 64-token generations on pure Mel EXL3 3.17 bpw with Q8 keys and values. The same-workload untraced control measured 15.11–15.14 late decode tok/s with 1.96 s median TTFT. CUPTI measured positions 34 and 60 for each history. Each marked step matched the control’s expert counters. [Serving control](../c4-q8-scaling/c4-cold-experts.json) · [Solo trace](c1-trace.json)

| Across eight marked steps | Measured range |
|---|---:|
| GPU kernels | 33.26–34.66 ms |
| Host-to-device copies | 16.36–38.47 ms |
| Kernel and copy overlap | 0 ms |
| GPU idle | 10.99–22.26 ms |
| Pageable source per step | 0.45–0.98 GB |
| Host-to-device copy submissions | 382–769 |

A solo target of 40 tok/s allows 25 ms per token. The kernels alone exceeded that budget by 8.26–9.66 ms at all eight positions. Keeping their durations and serial order gives a kernel-only ceiling of 29.34 tok/s across these samples. Overlapping all copies with all kernels while maintaining the measured copy durations gives 28.68 tok/s. [Per-step budgets](decode-budget.json)

The grouped BF16 attention input projections took 6.58–6.59 ms per step. The attention output took 2.26–2.27 ms, the expert router projection 2.21 ms, and the vocabulary head 1.50–1.51 ms. The GPU also spent about 6.6 ms executing the selected expert product and 4.4 ms selecting the top eight experts. The router projection and top-eight selection execute as separate operations. [Kernel attribution](decode-budget.json) · [GPU timings](c1-trace.json)

All eight steps copied expert weights from pageable host memory. The marked workload sustained 24.50–30.44 GB/s during active copies. At the separately measured registered-host rate of 56.09 GB/s, the same payload would take 8.05–17.52 ms before accounting for host preparation or synchronization. [Copy and layer intervals](expert-windows.json) · [Transfer replay](../transport/report.json)

The eight steps recorded 471 expert misses. Every miss produced exactly nine expert copies, with 49 additional copies per step. The publisher stores these nine weight and scale fields in two contiguous runs per expert. Using two copies per miss at unchanged residency would reduce total submissions from 382–769 to 123–209 per step. A serving trial must measure the actual backing and wall-clock effect. [Call accounting](decode-budget.json) · [Publisher layout](../decode-transfer/live-header-layout.json)
