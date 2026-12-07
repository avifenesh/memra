# Four-user cumulative tuning on pinned uploads

The fastest measured four-user serving configuration uses six BF16 projection rules and pinned retained-expert uploads. Two further changes improved separate pageable configurations. Eight projection rules reduced GPU kernel time by about 13 ms on two captured steps. Four-grant decay reduced expert-upload submissions by 46.78% and improved late decode by 6.14–8.10%. The combined binary applies the original decay change to the qualified pinned-upload engine. [Pinned results](../c4-q8-pinned-retained/RESULTS.md) · [Projection results](../c4-q8-residual-projections/RESULTS.md) · [Retention results](../c4-q8-retention/RESULTS.md) · [Native changes](native.patch)

One model load runs three paired comparisons using the same pure Mel EXL3 3.17 bpw weights, Q8 keys and values, four clients, 795 prompt tokens and 64 generated tokens per client.

| Comparison | Baseline | Candidate |
|---|---|---|
| Projection cost on pinned uploads | Six projection rules | Eight projection rules |
| Retention cost on pinned uploads | Eight projection rules | Eight rules and four-grant decay |
| Cumulative serving gain | Six projection rules | Eight rules and four-grant decay |

Each comparison warms both configurations, then times four bursts in forward and reverse order. The trial retains original client timestamps, native uploads, dispatch counts and gather-worker CPU time. It checks all 28 full-vocabulary FP32 outputs, including the 10 uncertain positions, every HTTP token and all four natural answers. Six GPU markers cover the three configurations at grants 34 and 36. The primary session reserves 262,144 positions. [Serving trial](focused_serving.py)

The Linux CPU loopback test exercised 1,134 joint decode requests through real Layby HTTP and verified 360 late four-client grants with simulated native counters. It caught changed uncertain logits, a changed answer, a missing trace window, a missing round, a dropped pinned payload and different expert work between the projection-only arms. The combined configuration's GPU throughput, TTFT and quality are pending. [Loopback verification](protocol-check.json) · [Native build procedure](build_native.sh)

The native build passed 81 engine tests and 10 executable protocol tests on the Linux CPU. The sponsored deployment verified the binary, the composed runtime and the actual serialized decode options for all three arms before the GPU run. The seven-minute wake collects job `d72d6197`. [Build evidence](cache-build.json) · [Deployed request verification](composition.json) · [Sponsored job](job.json)
