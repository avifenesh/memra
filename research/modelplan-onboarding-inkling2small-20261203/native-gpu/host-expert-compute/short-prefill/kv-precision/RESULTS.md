# Inkling 2 Small KV precision

The active RTX serving trial uses four concurrent users, Q8 keys and Q5 values, with Q8/Q8 as its control. The earlier eight-client serving job was canceled in the GPU queue. The four-user protocol and job receipts are recorded in `../kv-c4-k8v5/`.

The CPU replay measures the error introduced at the attention output when only the cache representation changes. It uses 25 original-checkpoint sliding-window captures from five 8K prompts and two Mel-source global-attention captures from disambiguation QA prefixes of 172 and 251 tokens. The sliding captures cover positions 255 through 8191 and each query sees at most 1024 cached rows. Every trial uses the captured query, learned bias and sink. The replay reproduces the archived Q8 control for each capture before scoring alternative formats.

| Key / value bits | Global KV at 262,144 tokens | Window attention NMSE | Global attention NMSE |
|---|---:|---:|---:|
| 8 / 8 | 4.25 GiB | 0.00324% | 0.00379% |
| 8 / 5 | 3.50 GiB | 0.25266% | 0.20610% |
| 5 / 8 | 3.50 GiB | 0.00741% | 0.08123% |
| 8 / 4 | 3.25 GiB | 0.93912% | 0.89261% |
| 4 / 8 | 3.25 GiB | 0.02482% | 0.29363% |
| 4 / 4 | 2.25 GiB | 0.96221% | 1.16941% |
| 4 / 5 | 2.50 GiB | 0.27491% | 0.50575% |
| 5 / 4 | 2.50 GiB | 0.94386% | 0.96792% |
| 5 / 5 | 2.75 GiB | 0.25709% | 0.28474% |

NMSE pools squared output error over squared FP-cache output norm within each capture set. Q4 keys with Q5 values gave lower error than both Q4/Q4 and Q5/Q4 in every capture. The eight global layers require 4.25 GiB at full capacity with Q8/Q8 and 2.50 GiB with Q4/Q5. Short requests map the global cache on demand. Each Q5 group stores two scale bytes, sixteen low-nibble bytes and four high-bit bytes. A Q8/Q8 key/value group costs 68 bytes and a Q4/Q5 group costs 40 bytes.

With the other plane fixed at eight bits, moving V to four bits caused more output error than moving K to four bits in all 27 captures. Keys have a separate effect on attention weights. Mean attention-weight total variation from FP keys was 3.35% with Q4 keys, 1.60% with Q5 keys and 0.19% with Q8 keys across the window captures. Across the two short global captures it was 5.45%, 2.72% and 0.29%, respectively. Each capture contributes equally to these weight-shift means. The larger key width roughly halved the shift going from Q4 to Q5.

The highest-weight position, including the learned attention sink, also changed. Among 1,200 sliding-window head observations, Q4 keys changed the winner in 85, Q5 keys in 39 and Q8 keys in 6. Among 96 global head observations the counts were 9, 6 and 0. These repeated observations describe the two sampled layers.

The full-model trial holds the Mel EXL3 3.17 bpw checkpoint and expert placement fixed. It tests Q8/Q8, K5/V4 and K4/V5 with the same eight-client Layby prompts, 56 teacher-forced logit comparisons and four greedy disambiguation answers with archived same-model OpenRouter responses. Each answer has a 576-token budget with length stops recorded separately. The global captures contain at most 251 keys, so long-context retrieval remains an open question. Per-capture measurements and source hashes are in `attention-replay.json`. `replay.py` reproduces the table.

Native build `a41f82c608` passed 80 host-side Inkling tests with five ignored. `rtx-trials.json` records the submitted packages and native binary identity. The operator trial checks bytewise cache packing, the attention output against a CPU oracle, and isolated kernel timings. The serving trial records task grades, per-position logits, prompt and decode profiles, client TTFT and throughput. At submission, the existing 77-slot trial held the sponsored GPU lease.
