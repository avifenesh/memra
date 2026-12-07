# Four-user BF16 projections on Inkling 2 Small

The eight-rule Memra trace attributes **11.125 ms per four-token step** to four packed BF16 projections. Across two measured positions, each of the 48 layers issued separate query and gate projections, one grouped attention launch, an attention-output projection, and an expert-router projection. A separate final launch produced vocabulary logits. The profile reconciles every launch to the GPU trace. [Per-layer attribution](trace-profile.json) · [Serving result](../c4-q8-residual-projections/RESULTS.md)

| Projection | Measured GPU time across 48 layers | Useful packed weights per second |
|---|---:|---:|
| Query | 3.268 ms | 639.6 GB/s |
| Attention gate | 3.287 ms | 635.9 GB/s |
| Attention output | 3.466 ms | 603.4 GB/s |
| Expert-router projection | 1.104 ms | 118.4 GB/s |

Useful bandwidth divides actual packed weights and descriptors by measured kernel duration. The 384-output router launches 48 blocks in the stock four-user kernel. The other three matrices each have at least 4,608 outputs. [Checkpoint bytes and block counts](traffic.json)

Stock stages four user rows in shared memory and issues two block-wide barriers per 512 inputs. The candidate reads activation quartets directly into registers, shares each decoded 16-weight group across the four users, and uses warp-private shared memory for the ordered sum. The probe tests one and two output columns per warp, with four and eight warps per block, against stock and the same stock geometry with the paired weight decoder. Every arm preserves the original 16 FMAs and accumulation order. [Candidate](register_rows.cuh) · [Matched operator harness](operators.cu)

The sponsor's SM120a binary contains 128-bit activation loads in all four candidates and zero block-wide barrier instructions in those kernels. The stock kernels each contain two. The candidates use 56 or 72 registers per thread, with zero reported local or stack bytes. The four activation rows occupy 72 KiB or 96 KiB. Reading them independently per warp issues eight times the stock logical activation bytes with one output column per warp, or four times with two. The experiment times both cold and warm weights to capture the cost of this tradeoff. [Compiler evidence](build.json) · [Address accounting](traffic.json)

The serving checkpoint is pure Mel EXL3 3.17 bpw with Q8 keys and values. The operator replay uses four actual layer-zero matrices, with eight input vectors split into two four-user batches. The 6,144-wide attention-output inputs concatenate archived vectors. All 138,240 expected FP32 output values come from an independent CPU implementation using raw BF16 words. On the sponsor, the binary, fixture bytes and ABI were verified before acquiring GPU time. [CPU oracle](cpu-proof.json) · [Deployment](deployment.json) · [Sponsored trial](job.json)

The first forward and reverse order cycles select one implementation per shape. Separate order cycles test that decision, including when one direction regresses. Query and attention gate share a native shape rule, so the selector prices them jointly using measured serving costs. The operator result and any subsequent serving gain remain pending. [Selector](selection.py) · [Rejection checks](selection-check.json)
