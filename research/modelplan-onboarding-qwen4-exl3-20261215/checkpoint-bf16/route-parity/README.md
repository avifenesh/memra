# Checkpoint parity on the serving route

`qwen4-moe-route-checkpoint` starts memra-server's qwen4_moe route the way the server does: same configuration, seams, residency and warm-up. It then prefills the probe `1,2,3,4` with the route's own prefill schedule and writes the last row's logits. Each run used one GB10 under its sparklock lease, with the official BF16 source and the same Transformers 5.27.1 F32 oracle as the CheckpointParity gate above. [run.sh](run.sh) is the last run's script.

| Attempt | Commit | Seams (`MEMRA_Q4E_SEAMS`) | Result |
| --- | --- | --- | --- |
| [1](attempt-1/) | `7fb21b5` | `kvq=0,kvv8=0,trunkw8=0,pfw4=0,routerb16=0,idxq=f32` | Refused at warm-up. Switching off the BF16 router needs the F32 router copy that the loader drops |
| [2](attempt-2/) | `c73fc8b` | `kvq=0,trunkw8=0,idxq=f32` | Non-finite logit at token 248,077. The route masks the head rows past the tokenizer for sampling |
| [3](attempt-3/) | `de689eb` | `kvq=0,trunkw8=0,idxq=f32` | Failed: max abs 1.74e-3 against the 5.1e-5 band |
| [4](attempt-4/) | `de689eb` | the same, plus `pfgroup=0,pfmoe=0,pfgemm=0,pffa=0` | Failed, with logits bit-identical to attempt 3 |

In attempts 3 and 4, the route and the oracle agree on the argmax (token 5) and on the top 10 in the same order. Logits differ by 2.8e-4 on average and by up to 1.74e-3 ([compare.txt](compare.txt)). That is 34 times the F32 class band, and 219,053 of the 248,320 logits fall outside it. The four prefill seams of attempt 4 do not change this probe.

So the route is not the F32 reference program, even with its value-narrowing seams off. Its BF16 trunk and router twins and its own kernels are a different accumulation program. The runner now labels its tape `qwen4-moe-route-bf16-twins`, a class with no declared band, so the gate refuses the comparison. A band for this class has to come from a reference of the same program. Until one exists, the record stays NativeReference: the F32 reference executor passed CheckpointParity, and the route passed Serve and the five serving cells.
