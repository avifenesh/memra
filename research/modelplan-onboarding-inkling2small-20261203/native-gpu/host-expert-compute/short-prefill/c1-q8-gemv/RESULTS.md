# Solo packed BF16 projections on the RTX PRO 6000

Four matched positions from the qualified shortlist serving run contain 145 BF16 GEMV launches per token. The 48 grouped attention-input projections took the most time. The 384-output expert-router matrix read only 131 MB across all 48 layers and took about as long as the attention output projection, which read 2.09 GB. The following rates divide useful packed weight bytes by kernel time. [CUPTI attribution and checkpoint byte counts](profile.json)

| Projection | Packed bytes per token | Mean GPU time | Effective bandwidth |
|---|---:|---:|---:|
| Grouped attention inputs | 5.159 GB | 6.580 ms | 784 GB/s |
| Attention output | 2.092 GB | 2.263 ms | 924 GB/s |
| Expert-router matrix | 0.131 GB | 2.213 ms | 59 GB/s |
| Vocabulary head | 1.416–1.418 GB | 1.508 ms | 939–940 GB/s |

For one token, the stock router matrix has 12 blocks of 32 outputs. Two or four warps working on one output expand this grid to 96 or 192 blocks. The original activation layout also puts 16 different words in the same bank for a warp of scalar component reads. Transposing the 16 components into separate rows with padded pitch makes scalar activation stores and reads conflict-free in the address model. The native machine code includes 36 vectorized 128-bit shared loads in its 4,608-input kernel. The scalar-transposed variant uses scalar shared loads. Hardware timing will determine the tradeoff. [Bank calculation](profile.py) · [Compiled SM120a instructions](instructions.json)

The sponsored operator trial covers the exact six grouped attention matrices of layer zero, its expert-router matrix and its attention-output matrix. Eight captured layer-zero input vectors exercise signed FP32 values. The 6,144-wide output-projection input concatenates two captured vectors. An independent CPU implementation applied the original 16-input FMA order to raw checkpoint BF16 weights and recorded 161,152 reference output values. Each GPU arm must reproduce those outputs exactly. It measures separately after evicting the L2 cache and after warming each kernel. [Fixtures](fixtures.json) · [CPU reference](cpu-proof.json) · [GPU trial](job.json)

The checkpoint remains pure Mel EXL3 3.17 bpw with Q8 keys and values. Best measured solo Memra + Layby performance is 15.59–15.68 late tok/s with 1.95–1.97 s median TTFT. Operator and serving speedups for these GEMV changes are pending. [Verified serving baseline](../c1-q8-router/RESULTS.md)

## Sponsored scalar projection results

Seven scalar kernel arms reproduced all 161,152 independent CPU reference values under both cache conditions. Balanced held-back cold rounds selected two warps per output for attention inputs at 1.388× in each direction and four warps per output for the expert router projection at 3.060× and 3.236×. Warm held-back speedups were 1.551× and 3.930×. The stock attention-output projection remained the selected arm. Substituting these measured costs at matching layers of the solo shortlist trace projects a 3.04 ms reduction in GPU kernel time per token. Vector kernels and end-to-end token throughput have their own experiments. [Scalar timing and hashes](solo-gemv.json) · [Held-back selection](scalar-selection.json)
