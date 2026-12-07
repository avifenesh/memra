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
