# Remaining BF16 projections in four-user decode

On the qualified six-shape Memra configuration, 17 matrix operations per full-width decode step still used the generic BF16 kernel. The trace places the first 16 in pairs on layers 5, 11, 17, 23, 29, 35, 41 and 47. Each pair computes the dynamic key and value convolution projections before the layer’s router. The seventeenth computes the vocabulary head after the final expert reduction. The packed checkpoint headers confirm sixteen 32-by-4608 matrices and an emitted vocabulary of 200,058 rows. [GPU intervals and checkpoint verification](residual-plan.json)

| Measured GPU kernel time | Token 34 | Token 36 |
|---|---:|---:|
| Sixteen dynamic convolution projections | 7.90 ms | 7.99 ms |
| One vocabulary projection | 5.76 ms | 5.80 ms |

The dynamic projections together hold 3.66 MB of packed weights. The four-user experiment groups them with the existing attention projections. A second crossover on the same loaded model changes only the vocabulary projection to the shared-weight kernel. Each crossover has two warmups and four timed bursts in reverse order. Six CUDA markers check whether generic launches fall from 17 to one to zero. The experiment checks 28 full-vocabulary outputs against the archived Q8 control, four natural answers, generated tokens, TTFT and throughput. [Serving experiment](focused_serving.py) · [CPU protocol checks](protocol-check.json) · [Sponsored GPU job](job.json)

The first queued launcher expected four timed bursts. The paired crossovers produce eight. The replacement validates both burst orders and rejects a missing burst in the CPU protocol. The first job exited while waiting for the GPU lease. [Replacement receipt](previous-waiting-package/replacement.json)

## Sponsored serving measurements

The two crossovers ran on one model load with the existing pageable retained-upload path and Q8 keys and values. Four real Layby users generated 64 tokens each. The late rate covers tokens 35–64. The shared-weights kernel for the sixteen dynamic projections improved decode by 4.78% in both orders. Applying the shared-weights kernel to the vocabulary projection improved the seven-rule result by another 2.39–2.52%. Each comparison matched the expert work on all 60 timed late grants. [Serving receipt](c4-cold-router.json) · [Independent check from eight client timestamp logs](http-verification.json)

| Comparison | Rules | Late aggregate tok/s | Median TTFT | Full-request aggregate tok/s |
|---|---|---:|---:|---:|
| Dynamic projections | Six | 21.37 / 21.36 | 3.911 / 3.936 s | 17.93 / 17.87 |
| Dynamic projections | Seven | 22.39 / 22.38 | 3.923 / 3.916 s | 18.58 / 18.57 |
| Vocabulary projection | Seven | 22.39 / 22.35 | 3.928 / 3.945 s | 18.59 / 18.54 |
| Vocabulary projection | Eight | 22.96 / 22.89 | 3.940 / 3.904 s | 18.94 / 18.96 |

At grants 34 and 36, GPU kernel time fell from 77.51 and 78.90 ms with six rules to 64.68 and 65.53 ms with eight. Generic projection launches fell from 17 to one to zero as each rule was added. Even with transfers and host time fully hidden, keeping those final kernel durations would cap these two grants at approximately 61–62 aggregate tok/s. Three configurations reproduced all 28 archived full-vocabulary FP32 outputs, including all 10 low-confidence positions, all four HTTP trajectories and all four natural-answer paths. Each scored 3/4 alongside the archived same-model OpenRouter reference, with one local response reaching its output limit. [GPU traces and output checks](c4-cold-router.json)

The fastest verified complete configuration still uses six rules and pinned retained uploads. Combining pinned uploads with the additional two rules requires a matched serving run. [Pinned result](../c4-q8-pinned-retained/RESULTS.md)
