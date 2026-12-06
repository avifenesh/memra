# Inkling 2 Small KV precision

The CPU replay measures the error introduced at the attention output when only the cache representation changes. It uses 25 original-checkpoint sliding-window captures from five 8K prompts and two Mel-source global-attention captures from disambiguation QA prefixes of 172 and 251 tokens. The sliding captures cover positions 255 through 8191 and each query sees at most 1024 cached rows. Every trial uses the captured query, learned bias and sink. The replay reproduces the archived Q8 control for each capture before scoring alternative formats.

| Key / value bits | Global KV at 262,144 tokens | Window attention NMSE | Global attention NMSE |
|---|---:|---:|---:|
| 8 / 8 | 4.25 GiB | 0.00324% | 0.00379% |
| 8 / 5 | 3.50 GiB | 0.25266% | 0.20610% |
| 4 / 8 | 3.25 GiB | 0.02482% | 0.29363% |
| 4 / 4 | 2.25 GiB | 0.96221% | 1.16941% |
| 4 / 5 | 2.50 GiB | 0.27491% | 0.50575% |
| 5 / 4 | 2.50 GiB | 0.94386% | 0.96792% |
| 5 / 5 | 2.75 GiB | 0.25709% | 0.28474% |

NMSE pools squared output error over squared FP-cache output norm within each capture set. Q4 keys with Q5 values gave lower error than both Q4/Q4 and Q5/Q4 in every capture. The eight global layers require 4.25 GiB at full capacity with Q8/Q8 and 2.50 GiB with Q4/Q5. Short requests map the global cache on demand. Each Q5 group stores two scale bytes, sixteen low-nibble bytes and four high-bit bytes. A Q8/Q8 key/value group costs 68 bytes and a Q4/Q5 group costs 40 bytes.

Full-model validation uses the fixed Mel EXL3 3.17 bpw checkpoint, the measured expert placement and identical client prompts. The replay above measures neither answer quality nor serving speed. Per-capture measurements and source hashes are in `attention-replay.json`. `replay.py` reproduces the table.
