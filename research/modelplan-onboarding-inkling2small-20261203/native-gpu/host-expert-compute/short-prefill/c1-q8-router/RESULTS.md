# Solo top-eight expert selection

Across eight marked solo decode steps on the sponsored card, the exhaustive top-eight selector made 48 launches per token and took about 4.4 ms. The new request switch selects Memra’s existing parallel shortlist kernel on the same loaded model. Changes invalidate previously captured graphs for all sessions. Requests which omit the option use the original launch setting. [Measured kernel times](../c1-q8-trace/decode-budget.json) · [Native source changes](native.patch)

The experiment holds the pure Mel 3.17 bpw checkpoint, Q8 keys and values, placement, unsegmented transfers and prompt histories fixed. Four histories run twice in each mode, in opposite orders. Eight CUPTI markers independently identify all 48 router launches and measure their duration. The quality checks compare 28 full-vocabulary outputs, four 64-token HTTP generations and four natural answers with the archived same-model reference. [Serving trial](focused_serving.py) · [Sponsored GPU job](job.json)

The release passed 11 native protocol tests and 80 engine tests on the Linux CPU. Five GPU tests were skipped on that build host. The synthetic native/CUDA protocol exercised 949 real Layby singleton append requests per setting and rejected an incorrect selector launch count and a changed low-confidence output. [Native build](cache-build.json) · [CPU protocol](protocol-check.json)

The original waiting job shared the solo upload trial’s older grading module. The replacement pins and imports the complete scoring helper on the sponsored host before inference. The benchmark’s numerical and serving results are pending. [Replaced job](first-package/exit.json) · [Deployed import check](composition.json)
