# Remaining BF16 projections in four-user decode

On the qualified six-shape Memra configuration, 17 matrix operations per full-width decode step still used the generic BF16 kernel. The trace places the first 16 in pairs on layers 5, 11, 17, 23, 29, 35, 41 and 47. Each pair computes the dynamic key and value convolution projections before the layer’s router. The seventeenth computes the vocabulary head after the final expert reduction. The packed checkpoint headers confirm sixteen 32-by-4608 matrices and an emitted vocabulary of 200,058 rows. [GPU intervals and checkpoint verification](residual-plan.json)

| Measured GPU kernel time | Token 34 | Token 36 |
|---|---:|---:|
| Sixteen dynamic convolution projections | 7.90 ms | 7.99 ms |
| One vocabulary projection | 5.76 ms | 5.80 ms |

The dynamic projections together hold 3.66 MB of packed weights. The four-user experiment groups them with the existing attention projections. A second crossover on the same loaded model changes only the vocabulary projection to the shared-weight kernel. Each crossover has two warmups and four timed bursts in reverse order. Six CUDA markers check whether generic launches fall from 17 to one to zero. The experiment checks 28 full-vocabulary outputs against the archived Q8 control, four natural answers, generated tokens, TTFT and throughput. [Serving experiment](focused_serving.py) · [CPU protocol checks](protocol-check.json) · [Sponsored GPU job](job.json)

The first queued launcher expected four timed bursts. The paired crossovers produce eight. The replacement validates both burst orders and rejects a missing burst in the CPU protocol. The first job exited while waiting for the GPU lease. [Replacement receipt](previous-waiting-package/replacement.json)
