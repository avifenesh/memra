# Reusable expert slots for four-user Inkling decode

The sponsored RTX baseline uses 6,614 fixed experts and up to 426 reusable slots across 48 layers. One set of loaded weights serves all four Layby users. The candidate moves 339 same-layout resident experts into the host-backed pool and uses their former GPU weight budget for 339 additional reusable slots. Memra’s native loader admitted the exact same 84,924,495,360 bytes of fixed weights, base slots and shared upload scratch. Each of the eight borrowed tiers kept its original offsets and physical charge in the 2 MiB page replay. The checkpoint and Q8 key and value formats are fixed. [Native admission proof](static/static.json) · [Candidate policy](static/mean_4GiB-policy.json)

## Held-out decode and prefill

Eight earlier calibration trajectories determined the donor IDs. One frozen selection then ran on all 33 offsets of four distinct evaluation histories. These offsets share route histories. Each replay started with empty mutable slots and used the production four-session visitation and eviction code. The control reproduced the archived transferred and retained-fill bytes at every late step. The four prompts comprise one joint prefill grant of 795 tokens. Each of the 63 following decode grants emits four tokens. [Replay and input identities](static/static.json) · [Native replay driver](static.py)

| Frozen donors | Added slots | Median late H2D reduction | Extra joint prefill | Median net traffic saved per cohort |
|---|---:|---:|---:|---:|
| Conservative ranking | 98 | 4.85% | 1.14 GB | 6.93 GB |
| Mean ranking, 1 GiB budget | 86 | 3.98% | 0.97 GB | 5.64 GB |
| Mean ranking, 2 GiB budget | 171 | 7.75% | 1.95 GB | 10.84 GB |
| Mean ranking, 4 GiB budget | 339 | 13.70% | 3.85 GB | 18.09 GB |

The 339-slot policy saves a median 0.390 GB per late four-token step. Even the least favorable replay saved 13.98 GB over joint prefill and all 63 decode grants. Its GPU weight budget and KV capacity are fixed, while the actual 443-expert disk overlay requires 4.285 GB more tmpfs in the host wave. The boot wave shrinks by 4.287 GB. Historical available RAM leaves an estimated 2.884 GB of host-wave headroom. The loader checks current memory before staging. [Authenticated extent and page check](static/stage-check.json) · [Sparse wave plan](static/staged-placement.json.gz)

## Within-cohort adaptation

A second policy chooses donors after observing 16 or 33 grants in the current cohort. Each displaced weight incurs one device-to-host backup, ordinary reloads and a final host-to-device restore if its original slot is dirty. At a 4 GiB reserve, the 16-grant policy saves 0.332 GB per late step and a median 7.79 GB over the full decode after both directions are charged. The median payback is grant 41. Waiting 33 grants saves 0.419 GB per late step but delays median payback to grant 53. [Causal replay](replay.json) · [Native donor transitions](replay.rs)

The sponsored serving trial brackets the expanded layout with two control loads. Every load uses the same pinned retained uploads, six projection rules, 256K primary reservation, Q8 KV and four short prompts. It records raw HTTP timings, expert traffic, CPU counters, the four answer paths, 28 forced logits and three CUPTI-marked decode steps. The replay results above count bytes. GPU throughput and TTFT for this layout are pending. [Sponsored job](job.json) · [Serving driver](focused_serving.py) · [Deployed protocol verification](composition.json)
