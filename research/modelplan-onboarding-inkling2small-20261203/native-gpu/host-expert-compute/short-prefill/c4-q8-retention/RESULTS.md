# Four-grant expert retention on the sponsored RTX

On one loaded Inkling 2 Small checkpoint, giving recent expert visits more weight improved four-user decode by **6.14% and 8.10%** in opposite timing orders. Both arms used immediate retained uploads, six BF16 projection rules, the pure Mel 3.17 bpw weights and Q8 keys and values. Four Layby clients submitted 795 prompt tokens in total and generated 64 tokens each. The primary session reserved 262,144 positions with 820 for each other session. [GPU result](c4-retention.json) · [Independent client and native event verification](http-verification.json)

| Timed arm, in run order | Late aggregate tok/s | Median user tok/s | Median TTFT | Full-request aggregate tok/s |
|---|---:|---:|---:|---:|
| Four-grant counts | 21.77 | 5.44 | 3.741 s | 18.34 |
| Four-grant decay | 23.10 | 5.78 | 3.636 s | 19.03 |
| Four-grant decay | 23.51 | 5.88 | 3.672 s | 19.12 |
| Four-grant counts | 21.75 | 5.44 | 3.815 s | 18.24 |

The late aggregate counts 120 delivered tokens over the shared wall-clock window from token 34 to token 64. Both schedules reproduced all 28 archived full-vocabulary FP32 outputs, including all 10 positions with top probability at most 0.90. Every 64-token HTTP sequence and all four natural-answer paths matched. Both native schedules and the archived same-model OpenRouter reference scored 3/4. One local answer reached the output cap. [Original client timestamps and counters](raw-http.tar.gz) · [Verification code](verify_retention.py)

| Mean per late four-token step | Four-grant counts | Four-grant decay |
|---|---:|---:|
| Total expert weight uploads | 2.925 GB | 2.827 GB |
| Immediate retained uploads | 1.627 GB | 0.818 GB |
| Other expert uploads | 1.298 GB | 2.009 GB |
| Expert upload submissions | 1,208.4 | 643.1 |
| Gather preparation reported by Memra | 26.01 ms | 39.50 ms |
| Process CPU cores during the late window | 1.52 | 1.86 |

Decay reduced total expert bytes by 3.36%, immediate retained bytes by 49.74% and upload submissions by 46.78%. It moved more work to the host gather workers, whose measured core usage rose from 0.69 to 1.11. Each arm reproduced its own per-step traffic in the second timing order. The separate six-projection pinned-upload result remains the strongest qualified C4 configuration at 23.29–24.15 aggregate tok/s. Measuring decay and eight projection rules on that pinned path requires one combined native build. [Per-arm counters](http-verification.json) · [Pinned-upload measurements](../c4-q8-pinned-retained/RESULTS.md)
