# Expert placement and attainable decode throughput

The verified short-prompt Layby results for Inkling 2 Small on the sponsored RTX PRO 6000 are 17.105 pooled solo decode tok/s and 27.951–28.159 aggregate tok/s across four users. Median TTFT was 1.937–1.951 s solo and 3.908–3.920 s with four users. These use pure Mel EXL3 3.17 bpw, Q8 keys and values, and a 262,144-position primary allocation. The measurements cover short occupied contexts. [Solo original client receipts](../c1-q8-segmented-projections/original-client-check.json) · [Four-user client and device evidence](../c4-q8-joint-shortlist/qualified-limits.json)

## Where the time goes

Summing every GPU kernel in four solo marked steps gives 25.93 ms/token. Two four-user steps give 53.82 ms per four tokens. With the same serial kernels and all exposed CPU and transfers removed, those rates would be 38.56 solo and 74.32 aggregate. For 40 solo and 100 aggregate the time budgets are 25 and 40 ms. [Measured kernels and arithmetic](kernel-budget.json)

| Mean time per marked grant | Solo | Four users |
|---|---:|---:|
| Selected expert matrix products | 6.37 ms | 21.14 ms |
| BF16 projection kernels | 8.48 ms | 14.02 ms |
| All other GPU kernels | 11.08 ms | 18.66 ms |
| Exposed host and transfer time that would fit if both named groups doubled in speed | 6.49 ms | 3.76 ms |

Doubling only expert product speed on the four-user trace would still take 43.25 ms of GPU time. The live baselines and measured GPU clocks make expert reuse, BF16 projection speed, and scheduling independent targets.

## One placement to test

The frozen candidate turns 680 fixed experts into reusable GPU slots at the same allocation. It retains 5,934 fixed experts and makes up to 1,106 slots available at short context. The native loader preserves 84,924,495,360 bytes of fixed, base-slot and shared allocation, and preserves every borrowed tier's offsets and rounded sizes. The OS-backed file holds an additional 8,763,199,488 bytes. The original sparse boot and host files have the same backed pages in every shard. [Frozen native policy](disk/expert-policy.json) · [Placement and source verification](disk/disk-check.json)

The replay uses eight disjoint decode-calibration prefixes and four prompt-only calibration cases. Four further recorded histories are evaluated individually with native singleton LRU and together with native four-user decayed retention. The joint figures summarize 33 correlated offsets of those four histories. The singleton fixture separates the four streams of the historical synchronous capture. It does not establish routing on the current solo engine. All runs charge the complete recorded prompt expert union and 63 decode grants. The comparison among placement sizes also informed the choice of 680. Native routes from the current serving engine provide the prospective check. [Archived trajectories and selection](prefill-first.json) · [Frozen preceding calibration order](frozen-frontier.json)

| Extra reusable slots | Extra file payload, GB | Solo late GB/token | Four-user late GB/step | Median net saved through prefill and 63 decode grants, solo / four users |
|---:|---:|---:|---:|---:|
| 0 | 0.00 | 0.739 | 2.686 | 0.00 / 0.00 GB |
| 339 | 4.35 | 0.608 | 2.229 | 3.88 / 24.24 GB |
| 512 | 6.57 | 0.574 | 2.080 | 4.62 / 31.09 GB |
| **680** | **8.76** | **0.550** | **1.980** | **4.63 / 35.32 GB** |
| 1,024 | 13.10 | 0.517 | 1.807 | 2.88 / 40.60 GB |
| 1,536 | 19.54 | 0.497 | 1.655 | −2.66 / 41.26 GB |
| 6,614 | 83.82 | 0.696 | 1.445 | −100.56 / −52.64 GB |

Ranking the candidates first by calibrated prompt demand matters. The old 339 decode-ranked donors saved a median −0.17 GB solo through grant 63. With the new 680 choice, the additional prompt transfer was 1.22 GB median solo and 3.01 GB joint. Every history recovered this cost by grant 34–44 solo or 7–25 joint. The worst savings through grant 63 were 2.26 GB solo and 31.12 GB joint. The candidate touched an average 2.55 GB and 4.48 GB of distinct donor-file weights over prompt and decode. Storage reads depend on actual residency. [Trajectory receipts](prefill-first.json)

## Bandwidth and scheduling headroom

On the 680 placement, free choice of initial cache contents and exact foreknowledge of the next 30 grants reduce minimum mean host demand to 0.222 GB/token solo and 1.234 GB/step joint. Native causal replay uses 0.550 and 1.980 GB, respectively. These differences price potential cache-policy improvements. The warm relaxation also reproduces the prior synchronous four-user control minimum to the byte. [Two-resource service model](service-bound.json)

At the sponsored card’s measured 1,534 GB/s streaming read rate and 56.09 GB/s registered host-copy rate, the candidate’s causal routes price at a mean 95 solo and 114 aggregate tok/s **in a bandwidth-only scenario**. The calculation assumes one read per distinct selected expert, perfect cross-layer overlap, and zero arithmetic, KV, CPU and launch time. The measured kernel totals above show why those bandwidth figures cannot predict serving throughput.

## Hardware verification

The independent CPU-only native checker matched 1,123 experts, 13,476 planes and 15,836,456,448 bytes. It rejected a re-sealed, deliberately corrupted donor, then accepted the restored overlay. The disposable 15.89 GB qualification copy was removed from Linux. [Native verification](disk/disk-qualified.json) · [Scratch cleanup](disk/scratch-cleanup.json)

Sponsored job `55453873` passed composition and all 16 request-shape checks against the 17.105 tok/s solo control. The serving driver measures control, candidate, and returning control with the same four independent Layby prompts and 480 late decode grants. It checks 28 full-vocabulary heads, original answers, output tokens, and the raw HTTP turns. Serving promotion requires quality preservation and faster decode in both paired orders. TTFT and transfer behavior are reported alongside throughput. [Deployed request and allocation checks](solo-680/preflight.json) · [Hardware job](solo-680/job.json) · [Placement receipt verifier](../c1-q8-adaptive-residency/placement_receipt.py)

Fresh C1 and C4 native route captures are independently replayed through the candidate. All 63 native upload and cache-counter pairs must identify one tier. GPU service projections also require matching input/output, starting positions and all 48 per-layer CUPTI byte counts. The regression test rejects a one-byte transfer mismatch, an incorrect GPU layer count and mismatched token I/O. [Live route evaluator](price_live.py) · [Protocol check](live-protocol.json)

The sponsored filesystem reported all probe pages resident and zero physical reads or major faults on three advisory eviction attempts. The same observer detected all three evictions, storage reads and major faults on the Linux CPU helper. Monitor elapsed serving time, GPU transfer stalls and client TTFT when evaluating file backing. [Sponsored probe](sponsor-cache.json) · [Linux calibration](linux-cache.json)

## Four-user placement trial

Sponsored job `99759d0d` uses the binary and serialized settings that delivered 27.951 and 28.159 aggregate tok/s. Both arms use the same checkpoint and Q8 keys and values. The only treatment changes 680 fixed expert placements into reusable GPU slots. Native allocation remains 84,924,495,360 bytes. The bracket runs the original placement, the candidate and the returning original placement. Each load has two timed four-client bursts, for 180 late decode steps and 24 HTTP turns. [Guest checks](joint-680/preflight.json) · [Placement controls](joint-680/placement-control.json) · [Job](joint-680/job.json)

The observer discovers native copy workers during the timed decode window. The receipt verifier independently replays client timestamps, session tokens and late native transfer counters. A calibration from two archived client bursts exercises its rejection of a changed transfer byte count, worker count, TTFT or uncertain logit vector. Current placement throughput and TTFT await the GPU crossover. [Receipt verifier](joint-680/verify.py) · [Calibration](joint-680/receipt-protocol.json)
