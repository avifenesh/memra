# Four-user cumulative tuning on pinned uploads

The four-user control for this trial uses six BF16 projection rules and pinned retained-expert uploads. Two further changes improved separate pageable configurations. Eight projection rules reduced GPU kernel time by about 13 ms on two captured steps. Four-grant decay reduced expert-upload submissions by 46.78% and improved late decode by 6.14–8.10%. The combined binary applies the original decay change to the qualified pinned-upload engine. [Pinned results](../c4-q8-pinned-retained/RESULTS.md) · [Projection results](../c4-q8-residual-projections/RESULTS.md) · [Retention results](../c4-q8-retention/RESULTS.md) · [Native changes](native.patch)

One model load runs three paired comparisons using the same pure Mel EXL3 3.17 bpw weights, Q8 keys and values, four clients, 795 prompt tokens and 64 generated tokens per client.

| Comparison | Baseline | Candidate |
|---|---|---|
| Projection cost on pinned uploads | Six projection rules | Eight projection rules |
| Retention cost on pinned uploads | Eight projection rules | Eight rules and four-grant decay |
| Cumulative serving gain | Six projection rules | Eight rules and four-grant decay |

Each comparison warms both configurations, then times four bursts in forward and reverse order. The trial retains original client timestamps, native uploads, dispatch counts and gather-worker CPU time. It checks all 28 full-vocabulary FP32 outputs, including the 10 uncertain positions, every HTTP token and all four natural answers. Six GPU markers cover the three configurations at grants 34 and 36. The primary session reserves 262,144 positions. [Serving trial](focused_serving.py)

The Linux CPU loopback test exercised 1,134 joint decode requests through real Layby HTTP and verified 360 late four-client grants with simulated native counters. It caught changed uncertain logits, a changed answer, a missing trace window, a missing round, a dropped pinned payload and different expert work between the projection-only arms. [Loopback verification](protocol-check.json) · [Native build procedure](build_native.sh)

The native build passed 81 engine tests and 10 executable protocol tests on the Linux CPU. The sponsored deployment verified the binary, the composed runtime and the actual serialized decode options for all three arms before the GPU run. The sponsored GPU completed job `d72d6197`. [Build evidence](cache-build.json) · [Deployed request verification](composition.json) · [Sponsored job](job.json)

## Paired Layby measurements

The 12 timed bursts contained 48 client turns. Each turn generated the same 64 tokens across its paired configurations. Median TTFT and late aggregate decode came from the original client timestamps. Each row shows the two treatment orders. [Client measurements](http-verification.json) · [Original timestamp and quality records](verified-client-records.tar.gz)

| Change | Control aggregate tok/s | Candidate aggregate tok/s | Client gain | Candidate median TTFT |
|---|---:|---:|---:|---:|
| Six to eight projection rules | 22.94 / 22.89 | 24.53 / 24.46 | 6.92% / 6.83% | 3.916 / 3.918 s |
| Add four-grant decay to eight rules | 24.55 / 24.52 | 25.86 / 25.75 | 5.34% / 5.01% | 3.936 / 3.925 s |
| Six rules to eight plus decay | 22.84 / 22.88 | 25.97 / 25.95 | 13.74% / 13.42% | 3.906 / 3.890 s |

At positions 34 and 36, the projection change saved 11.74 ms of GPU kernel time on average. Adding decay saved 8.73 ms of host-to-device transfer time outside kernels. Its kernel time increased by 0.62 ms. The candidate full-vocabulary logit digests matched on all 28 stored positions, including 10 uncertain ones. Six-rule control evidence records the same counts. Its individual logit digests were absent from this archive. Process-level CPU times were present, while per-worker samples were empty in all 12 bursts. [Paired GPU profiles and late work counters](paired-profile.json)

The independently measured 27.95/28.16 aggregate tok/s engine used the same session positions and five expert cache and transfer counters at all 63 measured decode grants as the eight-rule decay arm. The two GPU markers had identical transfer byte counts. The faster engine spent 11.06 ms less in kernels at both markers. These two measurements crossed releases. The 680-slot placement trial uses the faster binary and its original decode options. [Serving control](../c4-q8-residency-frontier/joint-680/placement-control.json)
