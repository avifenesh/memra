# Coalescing solo expert uploads

The sponsored GPU trace counted 471 expert misses across eight solo decode steps. Each miss submitted nine host-to-device copies. The publisher stores the nine fields in two adjacent runs. At the same misses and bytes, two submissions per miss would bring the total from 382–769 to 123–209 per step. The GPU trial measures how many copies Memra actually submits, their duration and the effect on serving. [Original GPU trace](../c1-q8-trace/RESULTS.md)

The experiment uses one model load, four fixed histories and the normal Layby singleton append path. Each history runs with each setting twice, in opposite orders. The 480 timed late tokens are collected before profiling. Eight subsequent GPU markers check copy calls, bytes, source memory, idle time and the decoded token. Quality checks use 28 full-vocabulary outputs and four natural answers graded against the archived OpenRouter answers. The CPU protocol exercised both native request settings end to end using synthetic native replies. [CPU qualification](protocol-check.json) · [Sponsored GPU run](job.json)

The first deployed package exited before model load because its baseline grading module predated natural-answer scoring. The replacement pins the same grader as the completed four-user trial. Its serving driver and grading imports were exercised on the sponsored host before running inference. [Original exit](first-package/c4-error.json) · [Deployed import check](composition.json)

## Sponsored GPU result

Across 16 raw Layby responses, grouping transfers reached **15.03 and 15.13 late tok/s**. Individual field copies reached 14.44 and 14.91. Pooling the two rounds gives 15.08 versus 14.67 tok/s, a 2.80% gain. Grouped median TTFT was 1.981 and 1.989 s, versus 2.062 and 1.975 s with individual fields. Per 120 timed tokens, expert upload calls fell from 63,262 to 14,073. Both settings generated the same 64 tokens for all four prompts in both orders. [Raw HTTP verification](http-verification.json)

At four matched positions, grouping reduced GPU idle time by 3.44–9.03 ms and shortened the complete step by 2.02–5.95 ms. Active H2D time increased by 1.38–3.07 ms while byte counts matched exactly. All 28 vocabulary outputs matched bit-for-bit, including the 10 uncertain positions. Both modes scored 3/4 on the four natural answers and reproduced their token paths. The archived OpenRouter score was also 3/4. One local answer reached the generation limit. [Full result](c1-trace.json) · [Independent verifier](verify_uploads.py)

The follow-up measures grouping with shortlist routing enabled for every request. [Cumulative trial](../c1-q8-combined/job.json)
