# Immediate and deferred pageable expert delivery

Four Layby users ran the same pure Mel EXL3 3.17 bpw model with Q8 keys and values, six projection rules, 795 prompt tokens and 64 generated tokens per user. The primary slot reserved 262,144 positions. All 28 forced FP32 heads matched, all four natural responses and HTTP token sequences matched, and both Memra arms and the archived OpenRouter answers scored 3/4. [Serving report](c4-transfer.json) · [HTTP timestamps and trace digest](http-verification.json)

| Timed burst order | Late aggregate tok/s | Median TTFT | Full-request aggregate tok/s |
|---|---:|---:|---:|
| Immediate | 21.448 | 3.922 s | 17.94 |
| Deferred | 21.173 | 3.895 s | 17.85 |
| Deferred | 21.365 | 3.922 s | 17.90 |
| Immediate | 21.397 | 3.885 s | 17.98 |

Deferring moved 26.56 GB of unchanged retained expert payload onto the upload stream over 30 late grants in each burst. Decode was 1.28% and 0.15% slower in the two timing orders. The marked steps showed 1.04–1.35 ms of copy/kernel overlap with immediate uploads and 5.58–6.73 ms with deferred uploads. The router-to-first-product intervals fell from 89.9–94.6 ms to 39.0–46.5 ms summed over 48 layers, while the intervals between first and last products grew from 58.2–69.6 ms to 103.1–122.9 ms. Both arms transferred the same expert bytes and made the same expert upload calls at each marked step. [Per-layer CUDA intervals](route-timeline.json)
