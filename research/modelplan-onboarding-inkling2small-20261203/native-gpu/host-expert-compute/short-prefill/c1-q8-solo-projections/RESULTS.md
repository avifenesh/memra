# Selected solo BF16 kernels in Memra serving

Native commit `4914c93b15` adds the selected single-row packed BF16 kernels to the cumulative joint decoder. The attention-input group uses two warps per output for six measured matrices. The expert router uses four warps per output. Both variants preserve the 16-element FMA reduction order and its final ordered sum. A request field selects the kernels and invalidates graphs that captured the previous choice. [Native patch](native.patch) · [Selected kernels and held-back timings](../c1-q8-gemv/scalar-selection.json)

The crossover holds shortlist routing, expert retention, Q8 KV, checkpoint, prompts, native executable and HTTP protocol fixed. Each order covers four solo users with 64 output tokens per prompt, using the last 30 tokens for throughput. The candidate applies only on singleton append. Four matched CUDA positions check for 40 tuned attention-input and 48 tuned expert-router launches per token. The scorer compares 28 complete vocabulary heads, including 10 uncertain positions, and all four natural answer paths against both the returning control and the archived qualified serving run. [Experiment](focused_serving.py) · [HTTP verification](verify_result.py) · [Request and trace-check replay](protocol-check.json)

The operator study matched 161,152 independent CPU reference values and projects 3.04 ms less solo GPU work per token. End-to-end speed, TTFT and quality remain pending the sponsored serving trial. [Build script](build_native.sh) · [Scheduling and collection](reconcile.py)

The cumulative native binary passed 84 engine and 12 protocol tests. Six hardware- or checkpoint-dependent tests were skipped. Offline SM120a disassembly found 62 registers per thread for the attention-input kernel and 40 for the router kernel. Both have zero local or stack bytes. Their static FMA, weight-load and shared-memory opcode counts reproduce the selected operator builds. The compiler changed constant-load instructions. Sponsored job `bc2dce76` completed on the authenticated package. [Native build](cache-build.json) · [Disassembly](native-instructions.json) · [Deployed composition](composition.json)

| Paired order | Control decode | Tuned decode | Gain | Control median TTFT | Tuned median TTFT |
|---|---:|---:|---:|---:|---:|
| Control then tuned | 15.111 tok/s | 16.756 tok/s | 10.89% | 2.060 s | 1.937 s |
| Tuned then control | 15.898 tok/s | 16.946 tok/s | 6.59% | 1.923 s | 1.910 s |

The pooled tuned throughput is 16.851 tok/s. All 28 complete logit heads matched bit for bit, including 10 uncertain positions. The two modes followed identical timed and natural output paths. Both the local and archived OpenRouter runs scored 3/4 on the natural set, with one capped response. Sixteen single-client HTTP recordings underlie the paired measurements. [Raw client verification](http-verification.json) · [Full serving and CUDA report](c1-trace.json)

Across four matched GPU markers, mean projection time fell from 12.253 to 8.481 ms and total device kernel time fell from 29.776 to 25.946 ms. The tuned route still spent 23.281 ms in exposed H2D and 14.508 ms with no kernel or H2D on average. These are marked short decode steps. One stream at 40 tok/s requires 25 ms for the entire step. The verified trial uses field-by-field uploads. A separate serving job measures the cumulative change with the qualified grouped uploads. [Cumulative trial](../c1-q8-segmented-projections/RESULTS.md)
