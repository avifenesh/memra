# Resident-first execution with grouped expert packs and joint Q8 attention

Native commit `77cad59f7c` carries the qualified resident-first wave planner onto the joint-attention and shortlist checkout. The explicit `overlap_gather_grouped_resident_first` option retains grouped pinned fills on layers with a temporary expert bank. In a layer with only deferred retained fills it starts the already-resident products, issues the original pageable copies on the upload stream, and joins before consuming them. The precision dispatch rules, shortlist selector and visit scoring remain request-selectable. [Native patch](native.patch) · [Offline build](build_native.sh)

The six-rule precursor saved 2.84–4.88 ms of exposed H2D in two physical GPU grants and gained 1.81–3.69% in four-user HTTP throughput. The cumulative mode needs a separate matched serving measurement on the eight-rule joint path. [Precursor serving evidence](../c4-q8-resident-first/pinned-resident_first-verified.json) · [Precursor CUDA activity](../c4-q8-resident-first/cuda-verification.json)

The cumulative binary passed 83 engine and 12 protocol tests in the offline build. Six hardware- or checkpoint-dependent engine tests were ignored. The four-user crossover uses the fastest quality-qualified joint policy that gains in both orders versus the baseline, choosing by the smaller gain. Both arms then share the same policy, eight projection rules, joint Q8 attention, session allocation and executable. Only resident-first scheduling changes. The seven-minute wake stages this experiment once the parent’s client timings and quality hashes have been verified. [Build receipt](cache-build.json) · [Control selection](select_control.py) · [Serving crossover](focused_serving.py) · [Protocol replay](serving-check.json)

## Completed four-user serving crossover

The sponsored RTX ran the fixed Mel EXL3 3.17 bpw checkpoint with Q8 keys and values. Each measured burst delivered 64 tokens per user. The client timestamps cover 30 late joint decode steps in each order. All 28 full-vocabulary checks matched, including 10 uncertain positions. All 16 timed request paths matched. The natural-answer check scored 3 of 4 for both Memra and the hosted reference, with one capped response. [Original client records](verified-input-grouped-resident_first.tar.gz) · [Verified times and quality](grouped-resident_first-verified.json)

| C4 configuration | Forward aggregate tok/s | Reverse aggregate tok/s | Median per-user tok/s | Median TTFT in the two orders |
|---|---:|---:|---:|---:|
| Grouped control | 29.70 | 29.87 | 7.43 / 7.47 | 3.585 / 3.768 s |
| Resident-first | 29.77 | 30.42 | 7.44 / 7.61 | 3.716 / 3.689 s |

The paired gains are 0.25% and 1.84%. All five native expert-cache and transfer counters matched the earlier 27.95/28.16 control across every one of the 63 decode grants in all four bursts. Cross-run performance varied even on the grouped control. Median TTFT rose 131 ms in the first order and fell 80 ms in the other order. [Native crossover](c4-joint-resident.json) · [Per-grant accounting](paired-budget.json)

At positions 34 and 36, splitting eight and three resident-only layers saved 2.14 ms and 1.11 ms in their combined routed windows. Their exposed transfer time fell 1.74 and 0.74 ms. At position 36 the unchanged layers accumulated an extra 15.06 ms of idle GPU time. This accounts for much of the slower individual marker despite faster decode across its 30-step client window. The two samples average 54.04 ms of serial GPU kernels. The 30 late steps still move 2.827 GB of expert weights per grant. [Verified CUDA intervals](cuda-verification.json) · [Time by split and unchanged layers](paired-budget.json)
