# Sharing expert cache capacity across layers

The Mel EXL3 3.17 bpw checkpoint has two compatible expert-bank layouts across its 48 physical layers. Forty layers use 11,985,408-byte banks and eight use 15,966,720-byte banks. Each of the 18,432 experts was compared with its layer peers across all twelve tensor roles, shapes, dtypes and lengths. The study pools reusable slots within a geometry class while keeping the fixed expert IDs, Q8 cache allowance and total slot payload bytes.

The 680-donor placement has 1,106 mutable slots at short context and 757 at full primary occupancy. The table gives median **modeled bandwidth-only decode tok/s**. The oracle knows the future, can start warm and can bypass admission. The online policy starts empty and ranks experts using previous and current per-user route votes, decayed by 7/8 per grant. The online runs receive the same first 33 grants before the measured 30. Both models use the card's measured 56.09 GB/s host link and 1,534 GB/s device reads. [Per-case results](slot-study.json) · [Replay](replay.cpp)

| Occupied tokens and users | Layer-owned oracle | Shared oracle | Layer-owned online | Shared online |
|---|---:|---:|---:|---:|
| 256, one user | 83.06 | 87.84 | 59.90 | 61.81 |
| 256 each, four users | 128.93 | 142.28 | 94.73 | 96.34 |
| 262,144, one user | 58.80 | 61.33 | 47.35 | 48.27 |
| 262,144 plus three peers at 820, four users | 96.69 | 108.51 | 75.74 | 76.50 |

At full primary occupancy, sharing saves a paired median 238.9 MB of host traffic per four-user grant with perfect knowledge. The online policy saves 18.5 MB, with outcomes from a 33.0 MB regression to a 48.1 MB reduction. At short context it saves 18.0 MB with the expanded placement, and *adds* 24.8 MB with the current qualified 426-slot placement. The distinction matters for implementation. The replay supports investigating admission accuracy before spending GPU time implementing a shared allocator. [Source and checks](study.py)

The oracle minimizes host reads for equal-size slots. The bandwidth projection prices the resulting per-layer schedule. It omits CPU work, GPU arithmetic, launch gaps and allocator overhead. The four-user inputs are 33 correlated offsets of four archived decode trajectories. Deep context uses those routes with a larger Q8 occupancy charge. The native per-layer oracle matched its earlier independent traffic and throughput calculations across all eight configurations. Another 321 small cache problems checked the shared and private implementations against exhaustive search, fixed weights and causal prefix invariance. [Prior occupancy model](../../c4-q8-registered-resident/occupied-context.json)

## Static reassignment with native retention

A static alternative reassigns complete nine-tier slot ladders between compatible layers. It uses the existing Memra admission and decayed-retention code. Four slices from four separate calibration prompts selected the assignment, weighting the short and deep capacity cases equally. Native loader checks verified the fixed, base and shared byte charges, every cumulative page charge and every layer's new tier offset. The fitted policy was frozen before opening the held-out decode fixture. [Fitting code](fit_ladders.py) · [Frozen policy](fitted-expert-policy.json)

| Paired host traffic, MB saved per four-user step | 256 occupied | Full primary slot |
|---|---:|---:|
| Calibration mean | 121.11 | 127.40 |
| Held-out mean | 10.31 | −13.69 |
| Held-out median | 12.39 | −9.05 |
| Held-out offsets with lower traffic | 26 of 33 | 10 of 33 |

The deep regression leaves the original 680-donor slot ladder in the sponsored placement trial. The two static plans have identical fixed experts, exact source weights and GPU byte charges. The fitted plan has no measured serving result. [Native held-out results](trained-ladder-results.json)

The wake collector will reprice the cache policies on the host-pack trial's actual route capture. It attaches measured GPU kernel times only if the source reproduces 63 native transfer and cache counters, the timed input and output sequence matches, and all 48 layer transfer sizes agree. Its self-check reconstructs the existing resident-first step and rejects both a partial layer match and a token mismatch. [Live collector](live_windows.py)
