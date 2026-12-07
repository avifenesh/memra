# Solo top-eight expert selection

Across eight marked solo decode steps on the sponsored card, the exhaustive top-eight selector made 48 launches per token and took about 4.4 ms. The new request switch selects Memra’s existing parallel shortlist kernel on the same loaded model. Changes invalidate previously captured graphs for all sessions. Requests which omit the option use the original launch setting. [Measured kernel times](../c1-q8-trace/decode-budget.json) · [Native source changes](native.patch)

The experiment holds the pure Mel 3.17 bpw checkpoint, Q8 keys and values, placement, unsegmented transfers and prompt histories fixed. Four histories run twice in each mode, in opposite orders. Eight CUPTI markers independently identify all 48 router launches and measure their duration. The quality checks compare 28 full-vocabulary outputs, four 64-token HTTP generations and four natural answers with the archived same-model reference. [Serving trial](focused_serving.py) · [Sponsored GPU job](job.json)

The release passed 11 native protocol tests and 80 engine tests on the Linux CPU. Five GPU tests were skipped on that build host. The synthetic native/CUDA protocol exercised 949 real Layby singleton append requests per setting and rejected an incorrect selector launch count and a changed low-confidence output. [Native build](cache-build.json) · [CPU protocol](protocol-check.json)

The original waiting job shared the solo upload trial’s older grading module. The replacement pins and imports the complete scoring helper on the sponsored host before inference. [Replaced job](first-package/exit.json) · [Deployed import check](composition.json)

## Sponsored GPU result

The shortlist reached **15.59 and 15.68 late decode tok/s**, with median TTFT of 1.952 and 1.972 s. The exhaustive selector reached 14.37 and 14.93 tok/s on the same load. The two order-matched improvements were 8.48% and 5.03%. Pooling all 240 measured intervals per selector gives 15.64 versus 14.65 tok/s, a 6.76% gain. The sixteen raw Layby HTTP files reproduced each reported rate using arrivals for tokens 34 and 64. All eight prompt pairs generated identical IDs and recorded identical expert work. [HTTP verification](http-verification.json) · [Serving receipt](c1-trace.json)

All 28 forced full-vocabulary FP32 outputs matched exactly, including the 10 control positions with top probability at or below 0.9. The four natural answers matched the original selector. The local and archived same-model OpenRouter scores were both 3/4. One local answer reached the generation cap. [Quality measurements](c1-trace.json)

Across four matched positions spanning the higher- and lower-traffic prompts, the 48 router launches fell from 4.378–4.397 ms to 1.081–1.083 ms. The shortlist left 29.97–31.26 ms of serial GPU kernel time per token. Its mean kernel-duration ceiling at those four positions is 32.61 tok/s even if copy and host waits disappear. Reaching 40 tok/s on these paths requires removing another 4.97–6.26 ms of kernel time or running independent kernels concurrently. [Matched GPU markers](c1-trace.json) · [Ceiling calculation](verify_result.py)
