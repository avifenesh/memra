# Solo expert residency at the same GPU memory budget

Four held-out Inkling 2 Small histories provide 63 single-token grants each. The table reports decimal MB of expert weights sent per token, averaged over the last 30 grants per history. Eight other prompts supplied placement estimates. All four policies replay the same expert selections and sizes with the native slot allocator. The checkpoint is pure Mel EXL3 3.17 bpw with Q8 keys and values. [Replay and inputs](frozen-results.json) · [Native sources](native/source.txt)

| Expert placement | LRU | Four-grant votes | Decayed votes | Second-most-recent selection |
|---|---:|---:|---:|---:|
| Current placement | 739.2 | 735.9 | 704.6 | 741.4 |
| 98 swaps | 729.2 | 725.5 | 696.0 | 731.4 |
| 680 swaps | 749.4 | 746.9 | 718.1 | 749.5 |
| 339 fixed experts converted to slots | 625.6 | 623.9 | 615.1 | 637.7 |

Converting 339 fixed experts into reusable slots with decayed retention saved 124.1 MB per token across these histories. That represents 2.21 ms of transfer service at the measured 56.09 GB/s link rate. The placement needs another 4.285 GB in host tmpfs while keeping the same admitted VRAM footprint. The current placement alone saved 34.6 MB with decayed retention. Each case improved under both policies. Previous validation matched the archived route against only six of 120 live late byte counts. The current native route-capture job will supply the live tier and ordered selections for another replay. [Per-case results](frozen-results.json) · [Live reconciliation](reconcile.py)

On an Intel Core Ultra 9 275HX CPU, the 48-layer native slot planner took a median 7.20 µs with LRU and 19.06 µs with decayed retention. The median paired increase was 11.81 µs across eight interleaved sweeps with CPU affinity fixed. Actual sponsor-side costs include staging and copies. [CPU inputs and timing](cpu-cost.json) · [Planner tests](native-tests.log)

With current placement, a warm cache and perfect knowledge of future selections, the existing distribution of borrowed slots gives a lower bound of 464.24 MB per token. Moving 69 slots across layers reduces the pooled bound to 442.67 MB. With the 339 experts converted, the corresponding bounds are 319.74 and 314.62 MB, with 20 slots moved. These minima assume future routes, protect the active expert set and preserve the permanent base slots. They bound this trace under the modeled cache rules. The allocation solver matched exhaustive enumeration on 27 small cases. [Allocation results](slot-budget-frozen.json) · [Solver](slot_budget.py)

## Physical service budget on the qualified serving configurations

The four recorded solo positions imply 29.24 tok/s with current kernel times, perfect within-layer overlap and registered transfers at 56.09 GB/s. Keeping the same transfers, 40 tok/s requires 1.78× uniform acceleration of GPU kernels with zero exposed host work. At 2×, 1.30 ms per step remains on average for host and submission overhead. The heaviest marked step still exceeds 25 ms by 2.78 ms. With 1.5× kernels the most favorable placement must save at least 123.4 MB per token on exposed layers. A policy that saves those same bytes on layers whose transfers already overlap computation would have a smaller effect. [Physical service calculation](service-limits-control.json)

The two marked four-user steps transferred 2.944 and 3.427 GB. Moving those weights alone takes 56.80 ms on average, versus 40 ms allowed for 100 aggregate tok/s. Even free arithmetic would require removing 942 MB per marked step. The wider late-grant average of 2.827 GB implies a 583 MB minimum. At 1.5× kernels, the marked-grant model requires at least 2.111 GB per step removed from exposed transfer intervals. The calculation preserves layer dependencies and assumes perfect bandwidth and overlap. The live reconciliation will recompute the budgets for each placement and eviction policy only if all 120 late traffic counts and four marked layer traces match. [Measured steps](../c4-q8-joint-shortlist/joint-ceiling.json) · [Late-grant averages](../c4-q8-joint-shortlist/RESULTS.md) · [Budget solver](service_limits.py)
