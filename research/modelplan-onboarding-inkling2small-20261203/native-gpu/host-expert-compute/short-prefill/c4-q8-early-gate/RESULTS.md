# Starting expert computation during cold-weight transfers

Memra's four-user Inkling 2 Small decode uses three matrices per selected expert. Gate and up read the first two matrices, and down reads the third after activation. Native revision `b1b683bf800c1942d07ba1716284b6159b9eb6fd` adds opt-in `overlap_gather_early_gate` for temporary banks holding multiple experts. It preserves grouped uploads for retained experts, fills one pinned host buffer, copies the gate/up prefix on the upload stream and records an event for the compute stream. The down matrix can then transfer while gate/up kernels run. A second dependency orders the first down consumer after the entire copy. The pinned source and the device bank retain their existing reuse fences. [Native patch](native.patch)

## Timing budget on the qualified four-user route

The control uses the fixed Mel EXL3 3.17 bpw checkpoint, Q8 KV, shortlisted routing and decayed expert retention. The two profiled steps reproduced all original weight transfers across 48 layers. The table prices the additional event handoff at 10 µs for each affected bank. The model admits overlap only with the gate/up work of the consuming tile, with the original weight-transfer end time held fixed. [Trace reconstruction](gate_trace.py) · [Checked inputs and timings](protocol-check.json)

| Decode position | Affected banks | Down weights transferred after gate/up become ready | Modeled saving with 10 µs handoffs |
|---:|---:|---:|---:|
| 34 | 44 | 681.8 MB | 2.747 ms |
| 36 | 52 | 824.2 MB | 3.333 ms |

The production layout planner reproduced every field in two authenticated banks with two, three and four experts, using both whole-expert and separate-field host spans. On the Linux development CPU its additional metadata construction and retirement cost 0.148–0.327 µs per plan across the twelve cases. The timed interval excludes copying weight bytes. A prior CPU test measured packing 1.24 GB with four CPU workers pinned to cores, and an independent sponsored GPU test measured the transfer and projection chain. [Host timing](host-plan.json) · [Original operator results](../c4-q8-plane-uploads/RESULTS.md)

## Full serving trial

The two arms use the same native executable, model, session capacities and one loaded set of weights. The candidate changes only the cold-bank transfer dependency. Four Layby users run two warm-up bursts and two matched measurement orders with 64 output tokens per user. Both arms check four natural cases, 28 vocabulary heads and all timed token paths. For the same grants, cache decisions, total expert bytes and kernel counts must match. The additional copy count must equal the number of split banks. [Serving driver](focused_serving.py) · [Receipt collector](reconcile_trial.py)

The CUDA verifier compares transfers in layer order. Each replaced transfer must reconstruct its original byte size from one gate/up prefix and one down suffix on the same upload stream. It reports actual simultaneous execution of the down DMA and GPU gate/up/activation kernels, along with exposed transfer time and wall time. It attributes overlap to a particular consumer where the layer has only one expert tile. The full-model throughput and TTFT are pending. [CUDA verifier](gate_trace.py) · [Independent interval replay](check_hardware_trace.py)

The native release built for SM120a on the Linux CPU. The engine suite passed 87 tests and skipped seven. The request protocol suite passed all 12 tests. The authenticated package was submitted to the sponsored RTX as job `d2b582b4`. [Build receipt](cache-build.json) · [Submission](job.json)
