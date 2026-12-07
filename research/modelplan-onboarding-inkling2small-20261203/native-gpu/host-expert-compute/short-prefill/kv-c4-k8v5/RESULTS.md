# Inkling 2 Small at four concurrent Layby users

The selected cache uses Q8 keys and Q5 values in global and sliding-window attention. Both it and the Q8/Q8 control use the same native binary, expert placement and pure Mel EXL3 3.17 bpw checkpoint. The four simultaneous BBEH prompts contain 241, 244, 145 and 165 tokens. Each timed request generates 64 tokens. There is one warm-up and two measured bursts per cache. The runner checks the observed peak of four HTTP clients and collects CPU and GPU-related native counters with the timings.

The configured context limits are 262144, 820, 820 and 820 tokens. The trial measures short prompts. The four same-model OpenRouter reference answers include three correct answers. The RTX run compares complete answers up to a 576-token limit and records 28 teacher-forced logit distributions against the same-build Q8/Q8 control.

The two cache planes occupy 56 bytes per group of 32 elements for K8/V5 and 68 for Q8/Q8, including their two scales. At 262144 tokens the global cache accounts for 3.50 GiB and 4.25 GiB respectively. On-demand allocation makes the actual VRAM use depend on the live context.

`rtx-trials.json` identifies both sponsored jobs and the native build. The serving and isolated attention reports are collected separately. The prior eight-client KV serving job was canceled while waiting for the GPU. Its historical inputs and completed attention measurements remain available.

`live_timings.py` reads each finished four-client HTTP burst during the seven-minute wake, including while answer grading is still underway. It uses the pinned serving summarizer and the recorded SSE arrival and send times. It reproduced all eight recorded timing and concurrency metrics exactly on the first three completed bursts of the archived eight-user sharding run. Completed answer grades are tracked separately.

## Four-user startup verification

The first 1,024-row attempt verified all 29 device-preload shards and read 247,136,187,504 wire bytes. Native Memra returned ready. The Python runner then rejected the two 18 MiB rotation buffers because it assumed the eight-client workspace allocation. It exited before the host handoff and served zero requests. The prior attempt and device transfer receipt are archived under `previous-attempts/358c37e2`.

On this checkpoint the top-eight expert schedule uses at most 1,024 pairs, with hidden width 4,608 and intermediate width 2,304. The native allocator can share rotation buffers with the two unused mix planes starting at 1,792 workspace rows. At 1,024 rows it allocates 18,874,368 bytes for each rotation buffer. At 2,304 rows each separate allocation uses four bytes. `check_admission.py` verified all 55,296 expert projection shapes across 29 checkpoint headers and found zero dense EXL3 projections. Both cache formats passed positive handoff fixtures at widths 1,024, 1,791, 1,792 and 2,304. Both rejected an incorrect shared-tail flag and the historical allocation expectation at 1,024 rows. See `admission-check.json`.

Sponsored replacement `99d68fa0` uses this width-specific check, with the same binary, four clients, cache formats, placement and prompt protocol. Sampler `fe7e939c` is attached. The configured 262,144-token limit applies to the first client. All four trial prompts are short.

## Verified development build

The source is on `research/inkling2-small-native` at `6302eb84362dfe0aa09620e5ae0e70dd1fc606bc`. The clean SM120a build passed 111 host-side Inkling tests across the engine, model pack, reference and tokenizer. Five engine tests were ignored. Its CUDA images contain the same multiset of 1,026 executable section payloads as the pinned sponsor build. The complete binaries have distinct digests. The four-user trial uses the sponsor executable recorded in `rtx-trials.json`. Build commands, hashes, test counts and the CUDA section comparison are in `native-source-verification.json`.

## Four-user expert transfers

On archived Q8 routes for the four selected prompts, the production planner priced a single 795-token prompt grant and 63 four-user decode grants. Expanding the expert cache from 77 to 333 donor slots increased the prompt upload from 80.24 to 83.08 GB. Across 33 overlapping route windows, it reduced late decode uploads by 9.2–12.7%, with a median of 10.4%. All 33 windows showed lower combined prompt and decode traffic. An earlier sponsored C8 trial measured only 0.44–0.45× the 77-slot continuation speed with 333 slots. The four-user timing trial therefore retains the 77-slot layout.

At 77 slots, the native planner finds 0.69–0.98 GB per late four-user decode step that could transfer while already-resident expert ranks execute. The adjacent `c4-deferred-retained` experiment compares immediate and deferred transfers on one loaded K8/V5 model. It waits for the C4 baseline and checks identical forced logits, generated token IDs, actual deferred bytes, TTFT and throughput in both timing orders. The route replay measures transfer opportunities. The crossover measures time.

## Host gather worker count

The Linux CPU test used 12 systematically sampled waves from the 1,345 waves in the four-user joint prompt. Each pass gathered 703,033,344 bytes from the original checkpoint into two alternating host buffers. Every sampled payload matched its SHA-256 before and after timing. Each of the two runs used six balanced orders with no major or minor faults during the timed sweeps.

| Pinned workers | Linux gather throughput, run 1 | Run 2 | Process CPU time per sweep, run 1 |
| ---: | ---: | ---: | ---: |
| 2 | 26.30 GB/s | 26.84 GB/s | 48.7 ms |
| 4 | 30.58 GB/s | 31.21 GB/s | 79.5 ms |
| 8 | 32.62 GB/s | 34.11 GB/s | 121.9 ms |

Eight workers beat four in all 12 paired comparisons. The median paired speedups were 1.068× and 1.112×. The test measured preparation on an Intel Core Ultra 9 275HX with warmed source pages. The sponsored host probe runs after the matched serving bursts against the same 12 payloads in the mounted model and records CPU cost, faults, and throughput. The serving baseline uses four gather workers throughout both timing orders.

## Attention cost for the four selected prompts

A sponsored RTX CUDA trace records one eight-user Q8/Q8 decode step on pure Mel. The four prompts in the C4 trial occupied slots 1–4 of that capture. Across 48 layers, their 192 score launches took 4.922 ms and their 192 value folds took 7.838 ms of device time. The trace records the other four requests separately. The native batched attention entry accepts only Q8/Q8 session views. With K8/V5, the current engine batches the decode grant but dispatches attention separately for each session.

If the four scores in each layer ran concurrently for their recorded individual durations, followed by the four folds under the same assumption, their total would fall from 12.760 ms to 3.725 ms. This gives a modeled saving of 9.035 ms per decode step. A fused K8/V5 kernel needs its own timing and parity checks. The C4 deferred expert-transfer trial takes priority pending its measured effect on TTFT and decode.

`c8-attention-trace.tsv.gz` holds the captured CUDA events. `c8-attention-geometry.json` identifies the eight slots and source revision. Reproduce the attribution with `python3 profile_attention.py c8-attention-trace.tsv.gz c8-attention-geometry.json rtx-trials.json`. `c4-attention-attribution.json` retains the score and fold durations by layer and slot.

## Fixed-slot expert retention at four users

With the 77-donor layout held at 426 mutable expert slots across layers, each decode grant votes once per user for each expert that user selected. An opt-in Memra schedule retains older votes at 7/8 of their previous weight per grant. The control uses its existing four-grant history. Both schedules use the same first 11 grants to warm the cache.

On 33 overlapping archived Q8/Q8 route windows, all 33 used fewer host-to-device expert bytes with the decayed history. The median paired reduction was 2.96% over all 63 grants and 4.42% over the final 30. The late reduction averaged 125.4 MB per four-user grant in the median paired window. Immediate persistent-slot fills fell by a median of 49.52% while more of the expert traffic used staging buffers. A future-aware simulation with the same slot counts and empty starting caches put the median maximum full-window traffic reduction at 26.69%. These are byte counts on frozen routes. RTX timings and checks on actual K8/V5 outputs are pending.

To reproduce the byte counts, check out Memra `981bdb4d981a5d104436a23e9e54768017b47522` and run the command below from this directory with Python, NumPy and Rust available.

```sh
python3 cache-retention/run.py /path/to/memra cache-retention/c4-retention-routes.npz c4-expert-transfers.json /tmp/c4-retention.json
cmp /tmp/c4-retention.json cache-retention/c4-native-retention-report.json
```

The adjacent `c4-decayed-retention` trial resets mutable expert slots between bursts on one loaded K8/V5 model. After one warm-up per schedule it measures the control, candidate, candidate and control in that order. It records per-user and aggregate decode rate, TTFT, immediate slot-fill bytes and total expert upload bytes. Its quality checks compare 28 full logit distributions and all 64 output tokens for each of the four users.

The SM120a release executable for that trial passed 81 engine tests and 10 CLI tests on Linux with GPU visibility disabled. Five engine tests were ignored. `../c4-decayed-retention/cache-build.json` records the source revision, executable digest and test-log hashes.

## Checkpoint shard reads at four users

The C8 sharding study selected shards 2 and 26 for file backing using separate calibration data. The C4 control backs shards 2 and 3. Replaying both pairs on the same four-user expert misses and 77-donor placement lowered the bytes addressed in file-backed shards in all 33 route windows. The late-grant median reduction was 40.27%, or 87.43 MB per four-user grant. The remaining expert reads come from RAM-backed checkpoint shards. Changing the backing pair preserves total host-to-device bytes. Physical disk reads, host gather time and K8/V5 serving rates require measurements on the sponsored machine.

`c4-shard-exposure.py` uses the existing native replay and the checkpoint's indexed expert ranges. `c4-shard-exposure.json` records totals for each file and verifies the control's full and late host-to-device bytes against `c4-expert-transfers.json`.

The four-user physical test now has two verified layouts. Both use 6,614 fixed GPU experts, 426 mutable layer slots, the same per-expert ranges and identical weight hashes. The host preload requires 142,899,351,552 bytes of RAM-backed filesystem space with shards 2 and 3 file-backed, and 142,329,233,408 bytes with shards 2 and 26 file-backed. The candidate releases 570,118,144 bytes during the host preload and uses 574,812,160 additional bytes during the earlier device preload. These figures describe the checkpoint staging filesystem. Both layouts passed full authenticated payload readback and indexed native tensor reads in both preload waves. All 5,221,117,440 host bytes needed from candidate shard 26 came from the existing verified pack in the Linux qualification.

`../c4-shard-backing` contains the physical manifests and the K8/V5 crossover. The measured order is control, candidate, candidate, control. Each loaded model gets one untimed warm-up. Every burst starts with empty mutable expert slots. A Linux protocol check exercised the real Layby HTTP/SSE client with a native stand-in. All four measured bursts reached four concurrent clients and 30 full-width late grants. The quality check rejected one deliberately changed late logit while every generated token matched. Re-entering a finished trial preserved its completed loads. The sponsored run records TTFT, per-user and aggregate decode rate, host gather counters, native faults and read bytes against the four-user K8/V5 baseline.

## Measured shard placement at eight users

Eight concurrent Layby clients each generated 64 tokens on the sponsored RTX. These four bursts used the same pure Mel checkpoint, Q8 keys, Q8 values and 333-donor placement. The only treatment was which two checkpoint shards used file backing.

| Burst | File-backed shards | Late decode, aggregate tok/s | Median tok/s per user | Median TTFT, s | p95 TTFT, s | End-to-end aggregate tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First control | 2, 3 | 5.74 | 0.72 | 26.16 | 45.62 | 4.44 |
| First candidate | 2, 26 | 10.56 | 1.32 | 24.17 | 41.86 | 5.97 |
| Second candidate | 2, 26 | 10.68 | 1.33 | 24.41 | 41.33 | 6.00 |
| Returning control | 2, 3 | 5.38 | 0.67 | 26.25 | 46.30 | 4.25 |

In the two matched pairs, late decode improved 1.84× and 1.98×. End-to-end throughput improved 1.34× and 1.41×. The host gathered the same 3.00 GB per late grant across all four bursts. Average gather preparation fell from 796 to 234 ms in the first pair and from 869 to 226 ms in the second. All 56 full-vocabulary logit distributions matched the reference on each physical load. All 512 generated token IDs matched across treatments. Every burst kept all eight users active for 30 measured late grants. `c8-shard-backing-timing.json` records the four individual bursts and the paired changes.

The target remains four concurrent users, Q8 keys, Q5 values and the 77-donor placement. Its crossover profiles the host-side gather on both changed shards (3 and 26) and two shards with stable backing (2 and 23). The archived four-user routing window contained 1,055 staging waves over the last 30 grants. The 12 sampled waves cover 399,458,304 bytes. The probe checks these payloads and their actual filesystem placement before sweeping two, four and eight gather workers after the timed serving bursts. `../c4-shard-backing/decode-gather/fixture.json` records how to reproduce the sampled payloads.

## Repeated checkpoint loads

The original four-user placement fetched 247.14 GB for the device preload and 221.33 GB for the host preload. With a 16 GiB disk budget for this experiment, six packed shard extents occupy 16.91 GB and avoid 51.57 GB of repeated device downloads per warm load (20.87%). The cache lasts for one three-load crossover.

The Linux readback test used the original checkpoint and a fresh tmpfs destination for each load. It verified the six cached shards, a seventh uncached shard, the exact 19,384,303,616-byte tmpfs allocation and recovery from a same-size corrupt pack. Warm replay took 29.49 and 22.62 seconds with one worker, and 13.12 and 12.62 seconds with two workers. The sponsored crossover uses two replay workers and records actual preload bytes and time independently of request timing. `../c4-shard-backing/device-preload/cpu-readback.json` contains the Linux measurements. Its cold reads used a local copy of the publisher's checkpoint.

## Prompt grants and time to first token

On the sponsored eight-user Q8/Q8 run, the split prompt used 2,304 and 719 rows. A single 3,023-row grant took all eight prompts together. With the same inherited CPU affinity and the same generated IDs, the joint grant reduced gathered expert weights from 204.87 to 120.56 GB. Across the two paired bursts, p95 TTFT fell from 45.85–46.76 to 30.12–30.31 s. Median TTFT rose from 26.19–26.31 to 30.12–30.31 s because the shorter prompts waited for the entire grant. Pinning the four gather workers to CPUs 0–3 at fixed width produced whole-burst throughput ratios of 0.989× and 1.004× on the split prompt. The eight timed bursts, process counters, and 32 matching forced logit distributions are in `prompt-grants/c8-affinity.json`.

For four users, Layby scheduled all four selected prompts in one 795-row grant within the configured 1,024-row workspace. I replayed the three existing scheduling policies at every width from 398 through 795, plus the configured baseline. For each of the 1,195 schedules, the replay counts the expert weights transferred before each user's first token on frozen Q8 routes.

| Four-user schedule | Expert GB at the median user's first token | Total expert GB |
| --- | ---: | ---: |
| All four prompts together, 795 rows | 80.24 | 80.24 |
| Three whole prompts first, 551 rows | 74.62 | 134.81 |
| One user finishes first, 637-row workspace | 129.40 | 129.40 |

The three-prompt split achieved the lowest median first-token traffic, saving 7.0% while raising total traffic 68.0%. The earliest-first option delivered one user's first token after 51.61 GB. The field test therefore keeps all four prompts in one grant. These byte counts do not establish four-user TTFT. On the measured eight-user spans, the same native planner and archived routes reproduced sponsored expert bytes within 0.17% per grant and wave counts within four. The archived routes and the live measurements differ slightly.

`prompt-grants/c4-prefill-report.json` includes the per-user results and all five distinct trade-offs in median and total bytes. The following command reproduces the report using NumPy, Rust and the native source at `6302eb84362dfe0aa09620e5ae0e70dd1fc606bc`.

```sh
python3 prompt-grants/analyze.py prompt-grants /path/to/memra/crates/memra-engine/src/inkling2_gpu/expert_waves.rs /tmp/c4-prefill-report.json
cmp /tmp/c4-prefill-report.json prompt-grants/c4-prefill-report.json
```

The four-user shard crossover also samples native process and gather-worker CPU counters at the boundaries of its 30 full-width late decode grants. The Linux loopback check verified that the four measured windows aligned with the Layby throughput calculation. The RTX run records measurement overhead alongside its CPU deltas.

## Four-user permanent expert placement

The 77-donor layout has 6,614 permanent GPU experts and 426 mutable slots. I fitted 98 one-for-one permanent expert swaps across 42 layers using eight separate calibration histories. A swap keeps the same layer, EXL3 payload size and source-shard byte counts. The fit used every four-history combination at two decode offsets, giving 70 cohorts and 140 windows. Each swap had to score at least as well for both prompt traffic and decode traffic in every calibration cohort. The selection was frozen before the four target prompts and their 33 overlapping decode windows were evaluated.

| Method | Median reduction in full decode uploads | Median reduction over the last 30 four-user grants |
| --- | ---: | ---: |
| 98 permanent expert swaps | 1.26% | 1.30% |
| Decayed retention in mutable slots | 2.96% | 4.42% |
| Both changes together | 4.22% | 5.91% |

The combined method reduced late uploads in all 33 held-out windows. The median saving was 167.38 MB per four-user grant. Prompt uploads with the permanent swaps rose by 47.94 MB over the 80.24 GB joint prompt. On the 2+26 file-backing layout the new ranges add 4 KiB of tmpfs pages to device preload and 16 KiB to host preload. Counts were reproduced with the native retention code on fixed Q8 routing decisions. K8/V5 serving rates and output quality remain to be measured.

The native loader inputs keep 83,818,146,816 bytes of expert weights permanently on the GPU. A Linux CPU scan verified all 247,136,187,504 publisher bytes across all 29 checkpoint shards. The swaps changed which weight ranges belong to the host and device in 28 shards. For file-backed shards 2 and 26, the two compact host-pack deltas occupy 95,883,264 and 15,966,720 bytes. The production reader restored 7,054,884,864 host bytes from the packs and verified their hashes in a private Linux mount. `fixed-residency/loader/qualification.json` and `pack-qualification.json` in the same directory record the payload and loader checks.

`fixed-residency/frozen-policy.json` records the calibration-only swaps. `heldout-replay.json`, `combined-retention.json`, and `page-accounting.json` in that directory record the paired traffic and sparse-page checks. From this directory, the following command reproduces the combined replay using a Memra checkout with commit `981bdb4d981a5d104436a23e9e54768017b47522` available.

```sh
python3 fixed-residency/compose.py /path/to/memra cache-retention cache-retention/c4-retention-routes.npz cache-retention/c4-native-retention-report.json fixed-residency/frozen-policy.json fixed-residency/heldout-replay.json /tmp/c4-combined-retention.json
cmp /tmp/c4-combined-retention.json fixed-residency/combined-retention.json
```

I also evaluated all 406 ways to select two file-backed shards with the original 77-donor policy. Of these, 376 fit within the control's peak RAM-backed preload footprint. The calibration workload favored shards 2 and 24 for total prompt and decode traffic. On the held-out four-user workload they saved 219.43 MB of file-backed prompt traffic against 2 and 26, but increased late file-backed bytes by a median of 20.86% and increased them in all 33 windows. The RTX crossover retains 2 and 26. These figures count addresses in file-backed weights. Actual storage reads and gather timings are measured independently. `fixed-residency/file-selection.json` and `fixed-residency/file-heldout.json` contain the two evaluations.

## Grouped decode copies on the sponsored RTX

On the returning eight-user Q8/Q8 control, grouping transfer fields into segments reduced late copy calls from 58,882 to 14,622 in one pair and from 58,891 to 14,618 in the other. Late aggregate throughput was 5.53 and 5.48 tok/s with segments, against 5.58 and 5.49 tok/s with the original fields. All 56 forced logit distributions and all generated token IDs matched. The benchmark's equal-native-work check matched only one of 30 grant positions in the first pair and 29 of 30 in the second. This test gives no throughput reason to enable segmented copies in the four-user run. `c8-decode-copy.json` records the complete four-burst experiment.

## Four-client test of permanent expert swaps and mutable retention

The sponsored host initially had the stock pack for shard 2. Shard 26 and the two deltas for the new map were missing. Job `dc27e36f` verified the full 8,590,816,824-byte publisher object for shard 26, built its stock pack and delta, and installed the verified shard-2 delta. It then read 7,054,884,864 bytes in the production loader's order for each of the two maps. All four shard-stream SHA-256 digests matched the independent Linux check. The two maps use distinct byte ranges and equal payload sizes. The guest preparation took 71.09 seconds. See `fixed-residency/sponsor-pack-check.json`.

The `c4-fixed-residency` trial measures the incumbent map, the 98-swap map, and the incumbent again. Both maps use the same shards 2 and 26, native executable, Mel weights, K8/V5 cache and four short requests. The trial tests both the four-grant and decayed retention schedules on each load. It checks zero-wire host replay for both backing files at every load and captures the paired changes in TTFT, per-user and aggregate throughput, and late expert upload bytes. The combined change is compared directly to the incumbent four-grant schedule. The independent policy comparisons hold the retention schedule constant.

The Linux CPU preflight exercised the real loader's placement selection and four loopback Layby clients across six warm-up and eight timed bursts, with 30 full-width late grants in each timed burst. One deliberate change to the last logit distribution was detected for the swapped map. Replay skipped all three completed loads. The native events and logits in this check came from a CPU fixture. Sponsored serving results will be recorded in `c4-fixed.json`. The seven-minute wake watches the earlier four-user shard job and submits this experiment after the C4 baseline is available.

## Host gather copy and page size

On the Linux rig's Core Ultra 9 275HX, I replayed 12 prompt and 12 late-decode expert gather waves from the fixed checkpoint with four pinned native workers. The prompt sample moves 703.03 MB per sweep and the decode sample moves 399.46 MB. Both copy loops read the same physical weight pages, write to the same two alternating destination buffers, and produce matching payload hashes. Seven hardware counters ran for 100% of the measured windows. The workers incurred zero page faults in those windows.

| Native copy loop, four workers | Prompt gather speedup | Late-decode gather speedup |
| --- | ---: | ---: |
| 256-byte loop, original loop first | 1.045× (8/8 pairs faster) | 1.052× (8/8) |
| 256-byte loop, blocked loop first | 1.031× (8/8) | 1.053× (7/8) |

The blocked loop retired 37.2% fewer prompt instructions and 36.9% fewer late-decode instructions. A separate page-size experiment partially promoted 117.44–197.13 MB of eligible tmpfs mappings to 2 MiB pages. Allocated bytes stayed equal across arms. Across 24 pairs per workload, median gather speedups were 1.001× and 1.007×, respectively. The median page-walker active time on ordinary pages was 0.25–0.29% of worker cycles across the runs. The probe leaves the serving page layout unchanged. The full stock layout contains 133.43 GB eligible for promotion without allocating additional payload pages. Rounding every range outward would require an extra 8.61 GB, above the recorded 7.17 GB host headroom.

`gather-pages/loop-baseline.json` and `loop-block256.json` contain the paired copy measurements, and `collapse-*.json` and `populate-*.json` contain the paired page-size measurements. `full-layout.json` contains the exact footprint for both expert placements. To rebuild the two copy entry points on Linux, use Rust 1.97.1 and set `MEMRA_REPO` to the native checkout pinned in `gather-pages/copy-build.json`. From this directory run

```sh
build=$(mktemp -d)
cp cpu-gather/Cargo.toml cpu-gather/Cargo.lock "$build/"
cat cpu-gather/lib.rs gather-pages/block256.rs > "$build/lib.rs"
MEMRA_WAVE_COPY="$MEMRA_REPO/crates/memra-engine/src/inkling2_gpu/wave_gather_copy.rs" \
MEMRA_WAVE_POOL="$MEMRA_REPO/crates/memra-engine/src/inkling2_gpu/wave_gather_pool.rs" \
cargo build --release --offline --locked --manifest-path "$build/Cargo.toml"
sudo unshare --mount --propagation private python3 gather-pages/copy_schedule.py \
  "$MODEL" c4-host-gather.json ../c4-shard-backing/decode-gather/fixture.json \
  "$build/target/release/libinkling_c4_gather_profile.so" gather-pages/copy-build.json --first baseline
```

`MODEL` points to the original checkpoint shard directory. Repeat with `--first block256` to reverse which loop runs first in the copy-loop study. Both orders alternate the measured arms. The Linux perf timings cover CPU preparation.

The four-client follow-up tests both loops on one loaded K8/V5 model with the original expert placement. It resets the mutable expert cache before each burst, checks 28 teacher-forced logit distributions, records TTFT and aggregate and per-user decode tok/s, and compares transfer counts for every matched prompt and decode grant. The loopback fixture confirmed both wire settings reached prefill and decode. It detected a deliberately changed late logit and a 64-byte transfer discrepancy. Its receipt is `gather-pages/serving-protocol.json`. Sponsored RTX timings are pending.

## Redistributing the same expert memory at four users

I tested two ways to spend the same GPU memory on the fixed checkpoint. Calibration used eight separate histories, every four-history combination, and two offsets for 140 training windows. The held-out workload was the 795-token joint prompt and 33 overlapping four-client decode windows. The CPU replays run Memra’s native slot and retention code on archived Q8 routing decisions.

| Change | Median held-out late upload reduction, four-grant retention | With decayed retention |
| --- | ---: | ---: |
| Move the existing borrowed-slot allocations between equal-size layers | 0.21% | 0.28% |
| Fit each borrowed tier with up to 32 mutable slots per layer | 0.06% | −0.10% |
| Best allocation with advance knowledge of each held-out window, up to 32 slots per layer | 3.73% | 4.04% |

These rows use the largest tier, with 426 mutable slots. Each fitted allocation keeps the original 77 base slots and the original byte charge for each of the eight borrowed tiers, including during context growth. The hindsight row optimizes the largest tier separately for every window and retention schedule. All 33 native control byte totals reproduced the previous study for both schedules and both decode periods. The constrained allocator also matched exhaustive enumeration in 64 small cases. `slot-placement/fit.py`, `fit.json`, and `heldout.json` record the method, calibration and measurements.

From this directory, reproduce the held-out measurements for both frozen policies directly from the retained 370 KiB route fixture and the pinned native Memra source with

```sh
python3 slot-placement/verify_frozen.py "$MEMRA_REPO" --jobs 6
```

I also fitted permanent expert placement by maximizing average calibration credit. It exchanged 680 permanent experts within their original layer and checkpoint-shard size class. Late expert traffic fell 17.75% in calibration and 1.87% at the held-out median with four-grant retention. The held-out joint prompt grew from 80.24 to 82.04 GB, and total prompt-plus-decode traffic grew by 0.74% at the median. Against the previously qualified 98 swaps under decayed retention, the 680 swaps increased total traffic by 1.36% at the median and in 26 of 33 windows. The 98-swap placement remains the GPU crossover candidate. The original four-user baseline keeps its stock permanent placement.

`fixed-residency/study.py fit --mean-credit` selects the 680 swaps. The fit, independent held-out replay, combined-retention replay and sparse-page accounting are in `fixed-residency/mean/`. Rerunning the original fit reproduced its frozen policy byte for byte. These measurements price expert uploads. Four-client K8/V5 serving speed and quality still require the RTX.

After these experiments, rig disk cleanup removed the original `combined-memory-backup` directory, including the eight calibration histories and unpacked Mel checkpoint. Refitting from raw calibration requires those inputs. The published policies, paired measurements and held-out route fixture survived the cleanup.

## Sponsored RTX attention timing

The pinned native build ran both KV formats on two captured queries. Each number is the median of seven warm-stream intervals of 20 complete attention calls.

| Captured query | K8/V8 | K8/V5 | K8/V5 time increase |
| --- | ---: | ---: | ---: |
| Global, 251 keys | 67.84 µs | 82.20 µs | 21.18% |
| Window, 1,024 keys with ring offset 7 | 184.94 µs | 244.16 µs | 32.02% |

All four packed buffers per query matched their independent CPU encoding byte for byte. The K8/V5 attention outputs had relative L2 errors of 2.49 × 10⁻⁸ and 2.62 × 10⁻⁸ against the CPU calculation for the same encoding. The measurement includes score calculation, value accumulation and dispatch gaps. HTTP latency, decode tok/s and full-model quality are measured by the separate four-client serving trial. `kv8v5-operator/operator-report.json` records the individual timings. The follow-up in `kv8v5-fold-profile` captures CUDA kernel durations on the same binary and input buffers to identify which part of the operator accounts for the difference.

## Q5 value accumulation

The four-client serving job `99d68fa0` acquired the sponsored GPU and started the Q8/Q8 control at 23:27 UTC on December 6. It holds the lease through the Q8/Q5 trial. The sampler reported zero completed HTTP bursts during initial weight loading. The 262144/820/820/820 configured session limits and the four actual prompt IDs are recorded in `kv-serving-start.json`.

`kv8v5-fold-candidate/q5-fold.patch` computes the 32-channel Q5 lane once per output channel and indexes packed groups directly in each contiguous span. Both the float unpacking and chronological double-FMA accumulation use the original arithmetic. The width fallback retains the generic index calculation. The CPU test compiles the fold bodies directly from the candidate checkout and its Git parent. It produced 96,000 bit-identical channel sums across 540 ring and width cases, including the captured widths and window offsets.

Matched CUDA 13.1 builds produced identical disassembly for the complete Q8 accumulation kernel. The two Q5 inner loops in the candidate contain 105 instructions for four accumulations and 125 for two. The original Q5 kernel has 129 instructions for two. These are static counts. The RTX crossover `3ba9a9bd` checks complete FP32 output hashes for the original, rebuilt control and candidate on both real captures. Four order-balanced pairs per capture measure the complete operator, including the Q8 control. The separate CUPTI job `e2cad8eb` records per-kernel timing for the original. Both jobs are queued behind four-client serving.

## Selecting cold host weights within shards

I fitted two disk-backing maps on four archived prompts from the same checkpoint, with equal weight per prompt. The four target prompts and all their decode decisions were excluded from fitting. I recovered the physical offsets of all 18,432 experts from the original 29 signed-off header digests. A 211 KiB fixture stores the two consolidated weight intervals for every expert. The resulting replay reproduces the archived whole-shard byte counts exactly on the joint prompt and all 33 overlapping decode windows.

| Host disk backing | Joint prompt bytes addressed | Median MB addressed per late four-user grant |
| --- | ---: | ---: |
| Whole shards 2 and 3 | 4.507 GB | 218.53 |
| Whole shards 2 and 26 | 4.041 GB | 133.10 |
| Cold 64 MiB blocks | 0.980 GB | 21.05 |
| 443 cold complete experts | 0.719 GB | 13.84 |

The block map requires 190 intervals across 26 shards and exactly matches the 2+26 host RAM budget. The complete-expert map selects 443 host experts in layers 40–46. It reduces late disk-backed source traffic by a median paired 89.41% against 2+26. Every decode window improves. This is a count of addresses used by the production expert-cache schedule on frozen Q8 routes. Physical disk reads, CPU gather time, TTFT and K8/V5 serving throughput require the RTX crossover.

The complete-expert method uses Memra's existing byte-identical `StModel` overlay. Its sparse staging plan retains 104.261 GB of original shard pages during startup to allow comparison to the publisher's tensors. It retains 142.314 GB while serving, 15.44 MB below the 2+26 reference. The separate 7.073 GB expert payload resides on disk. These page charges exclude file cache, allocator and transport overhead. The same 6,614 permanent GPU experts occupy 83,818,146,816 bytes.

A native Linux check opened six selected experts from an authenticated checkpoint pack. All 72 tensors bound to the disk inode. Changing one trellis byte and recomputing the file receipt triggered the native base-tensor check. A second check kept the same `StModel` open while the loader truncated and repopulated all 29 tmpfs shard inodes. It released 95,846,400 tmpfs bytes. Every output byte read from the selected tensors had the same SHA-256 before and after the handoff. Full materialization uses only the six necessary source shards and authenticates each range before retaining the selected weights. The seven-minute wake collects the full native binding result.

`extent-backing/study.py` and `whole_experts.py` reproduce the two fits and held-out replays from the compact geometry and the earlier prompt and route fixtures. `prepare_stages.py` emits the complete sparse writer plan. `qualify_overlay.py` uses the existing backing writer and native inode checker, and `check_handoff.py` exercises the live mapping across the host handoff.

Linux then verified the full map from 13,294,382,592 downloaded publisher bytes and an authenticated local pack for shard 26. The real `StModel` bound all 5,316 physical tensors to the disk overlay. A separate test built the overlay with the RTX trial's staging helper from original checkpoint bytes in tmpfs. Both builds produced the same SHA-256. With the model open, releasing 7,076,216,832 bytes of tmpfs pages preserved the digest of every selected tensor. The test includes the publisher's marker and header pages, every selected source range, and all 29 original inodes. Check `extent-backing/full-verification.json` and `extent-backing/full-handoff.json` for the receipts.

`../c4-cold-expert-backing` runs one K8/V5 load on the sponsored GPU after the four-user baseline finishes. It reconstructs the verified disk overlay during device preload. The ordinary two-stage loader checks the actual tmpfs charge at boot and at host handoff. The trial uses the parent native binary, 77-donor policy, 262144/820/820/820 context limits and four 64-token outputs. The protocol measures one warm-up and two timed bursts with empty mutable expert slots each time, following the cold-reset protocol used by the two-shard crossover. It records TTFT, per-user and aggregate decode rate, native process I/O and four gather workers' CPU counters during the 30 full-width late grants. It checks all 28 teacher-forced logit hashes and generated IDs against the K8/V5 parent. The loopback test used four real HTTP clients and caught a changed late logit.

I also tested 32 uniform random selections with the same number of disk-backed experts in each of the seven layers. All 32 used exactly the same expert payload and fit the same RAM budget. Against 2+26, their median reduction in late file-backed bytes ranged from 9.17% to 39.19%, with a median of 24.12%. The fitted expert IDs reduced late bytes by a further 85.64% against the median random selection. The same-layer control and per-window counts are in `extent-backing/layer-control.json`.

## Four concurrent Layby users on the RTX PRO 6000

The Q8-key/Q8-value control returned 64 tokens to each of four simultaneous users. Their independent prompts contained 795 tokens in total. All four remained active through all 30 late decode steps in each timed burst. Decode rates cover tokens 34–64. End-to-end throughput includes prompt processing. The per-user rate is the median across the four users.

| Burst | Median TTFT | p95 TTFT | Decode tok/s per user | Aggregate decode tok/s | End-to-end aggregate tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.153 s | 11.153 s | 2.132 | 8.527 | 6.567 |
| 2 | 10.201 s | 10.201 s | 2.263 | 9.053 | 7.005 |

Prompt processing uploaded 80.254 GB of expert weights per burst. Memra recorded 8.988 s and 8.035 s in host gather preparation, respectively. During late decode, each four-user step uploaded an average of 2.93 GB and used 48 host router round trips. Mean gather preparation was 67.8 ms and 42.4 ms per step, while median native step time was 456.8 ms and 429.1 ms. The guest reported zero process read bytes during the sampled late intervals. These counters identify host gathering for prefill and expert transfer volume for decode as separate profiling targets. The replayed savings from disk placement still need a matched serving measurement.

`q8-control-timing.json` records both HTTP result digests, native counters and aligned device samples. The Q8-key/Q5-value run uses the same weights, prompts and four-client protocol.

The Q8/Q8 control and the same-model OpenRouter reference answered the same three of the four held-out questions correctly. Memra reached the 576-token grading limit on the fourth question before producing a final answer. `q8-control-grades.json` records the case-level decisions, output lengths and digests for the hosted reference. The RTX proceeded to load the Q8/Q5 arm after grading.

## Host gathering and GPU overlap at four users

Each late four-user step in the control uploaded an average of 1.298 GB through gathered waves and a further 1.630–1.631 GB outside those waves. The latter accounts for 55.7% of the expert bytes. Memra reported gathered byte counts for all 60 late steps in the two runs.

The two bursts returned identical tokens. At 28 of the 30 paired positions, their slot order, positions and nine native work counters also matched. Across these 28, the second burst's native round trip was 29.33 ms shorter on average and its host gather preparation was 27.40 ms shorter. The paired differences had a Pearson correlation of 0.922. These consecutive warm runs used the same implementation. The blocked-copy crossover measures how much time a change to the CPU copy loop saves. `grant_profiles.py` reproduces the per-step comparison in `c4-repeated-grants.json` from the serving receipt and the hashed HTTP measurements.

The Q8/Q5 transfer crossover in `../c4-deferred-retained` measures immediate and deferred retained uploads on one model load. After all HTTP timing bursts, it replays the first 36 decode grants of each arm, with two independent cold expert-cache resets, the baseline's actual slot order and the same four greedy output sequences. CUPTI starts after the first 33 replayed grants. It measures output indices 34, 35 and 36 in both arms. The report includes kernel and copy duration, their overlap, H2D time outside kernel execution, time with neither recorded kernel nor copy, and per-thread CUDA driver API times. Each pair carries separate checks for the same expert and gathered bytes.

The Linux request replay checked 72 four-user grants with reordered physical slots. The trace analysis rejected a mismatched token and a trace with dropped events. It also reproduced the published kernel, copy and idle times of a real single-stream RTX capture. Both the injection library and its deferred-enable probe compiled and linked against the sponsored host's CUDA installation. The Q8/Q5 trace requires the sponsored model crossover. The verification receipts are `../c4-deferred-retained/trace-check.json` and `trace-abi.json`.

## Measured Q8 keys and Q5 values with four users

The sponsored server finished both KV formats on the same pure Mel 3.17 bpw weights. All four users completed 64 output tokens per burst. The workload totaled 795 input tokens. Both caches kept all four users active for all 30 measured late steps.

| Keys / values | Timed burst | Median TTFT | Median decode per user | Aggregate late decode | End-to-end aggregate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8 / Q8 | 1 | 11.15 s | 2.13 tok/s | 8.53 tok/s | 6.57 tok/s |
| Q8 / Q8 | 2 | 10.20 s | 2.26 tok/s | 9.05 tok/s | 7.00 tok/s |
| Q8 / Q5 | 1 | 13.27 s | 2.08 tok/s | 8.32 tok/s | 6.15 tok/s |
| Q8 / Q5 | 2 | 10.54 s | 2.12 tok/s | 8.47 tok/s | 6.63 tok/s |

All three configurations, including the same Inkling model on OpenRouter, correctly answered the same three of four questions. On case 028 the correct answer was F. Q8/Q8 exhausted 576 tokens without a final answer, while Q8/Q5 finished with C after 176 tokens. Q8/Q5 retained the control's top token on 27 of 28 forced positions, including nine of the ten at or below 90% control confidence. Mean KL on those ten positions was 0.01122. The changed top token occurred on case 028 at forced position 12, with Q8/Q8 top probability 0.342. Two of the four requests shared all 64 greedy tokens across cache formats. The other two shared the first 11 and 60, respectively. See `c4-kv-comparison.json`, `kv-serving.json` and `serving-live.json` for the distributions, natural answer receipts and source digests.

Q8/Q5 moved 3.097 GB of expert weights per late step, including 1.773 GB through gathered waves. The Q8/Q8 control moved 2.929 GB per step, including 1.298 GB through gathered waves. The two Q8/Q5 bursts recorded 11.126 s and 8.392 s of prompt gather preparation. They had 27 late positions with matching native work counters and slot order. The second burst reduced native round-trip time by 9.73 ms and gather preparation by 8.94 ms on average at those positions. Each cache was measured on a separate load. The different generated paths and host gather times both matter when interpreting the timing differences.

## Recovering the expert capacity available with the smaller KV cache

The earlier 426-slot routing replays describe the largest tier in the policy. Memra lends unbacked global KV pages from session zero to the expert cache, with a two-page growth allowance per plane. The RTX driver reported a 2 MiB minimum allocation granularity using Memra's device allocation properties. At a short context, the native lending formula admits at most 426 expert slots with Q8/Q8 and **349 with Q8/Q5**. These are calculated ceilings. The original HTTP receipts contain the base cache size at startup. The follow-up reads Memra's actual borrowed bytes after decoding.

The candidate uses 55 more base slots in 33 layers and reuses the existing tier ordering. It promotes 671,141,376 bytes of expert payload from the borrowed tier to the base allocation. Allowing one extra 2 MiB page of rounding per changed layer gives an upper bound of 740,347,359 bytes, within the 805,306,368 bytes saved by changing the global value cache from Q8 to Q5 at the 262,144-token cap. The fixed 6,614 GPU experts, checkpoint bytes and 127,733,760-byte staging bank stay identical. At 820 tokens the calculated ceiling returns to 426 slots. The full-capacity budget calculation and the measured short-prompt workload are recorded separately.

On 33 overlapping four-user windows of frozen Q8/Q8 routes, restoring the short-context tier reduced late total uploads in every window. The median paired saving was 166.17 MB per grant, or 5.68%. Direct fills of retained slots increased by a median 307.70 MB per grant. The RTX test therefore measures actual throughput as well as total bytes. `slot-placement/restored/` contains the runnable policy, budget arithmetic and native replay. The separate `../c4-restored-slots` run verifies the effective borrowed tier, all 28 head hashes and four 64-token output sequences. Its two timed bursts use the same two backing shards and warm-up protocol as the completed Q8/Q5 run.

## Faster Q5 attention on the sponsored RTX

The Q5 value-fold candidate completed four order-balanced timing pairs per capture. For the full global attention call at 251 keys, median operator time fell from 82.17 µs to 65.79 µs, a 1.249× paired speedup. For window attention at 1,024 keys with ring offset seven, it fell from 244.20 µs to 177.07 µs, a 1.379× speedup. Both complete FP32 outputs matched the original byte for byte. The Q8/Q8 control ratio stayed within 0.1% of 1.0 in every pair. The hardware operator receipts are under `kv8v5-fold-profile/` and `kv8v5-fold-candidate/`. The serving executable built from this patch needs its own four-user timings.

## Host backing for cold experts on four Q8/Q5 requests

Memra kept the same checkpoint, executable, GPU expert policy, 795 prompt tokens and 64 generated tokens per user. The candidate placed the complete tensors for 443 infrequently selected experts in a 7.07 GB file-backed overlay. All 5,316 tensors were authenticated before use. The same Layby workload digest covered both placements and both bursts.

| Host backing | Timed burst | Median TTFT | Median decode per user | Aggregate late decode | End-to-end aggregate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing shard placement | 1 | 13.27 s | 2.08 tok/s | 8.32 tok/s | 6.15 tok/s |
| Cold expert tensors | 1 | 3.93 s | 2.34 tok/s | 9.38 tok/s | 8.75 tok/s |
| Existing shard placement | 2 | 10.54 s | 2.12 tok/s | 8.47 tok/s | 6.63 tok/s |
| Cold expert tensors | 2 | 3.89 s | 2.36 tok/s | 9.45 tok/s | 8.81 tok/s |

Both cold-expert bursts reproduced all 256 greedy output tokens and all 28 sampled full-vocabulary FP32 logit vectors from Q8/Q5. The full natural-answer scores for this checkpoint and KV format are in the preceding quality comparison. The host-backing test used separate model loads and explicitly cleared expert retention before each burst.

Each prompt burst gathered 80.19 GB in 1,344 waves. Host preparation fell from 11.13/8.39 s to 1.82/1.76 s. Whole-process prompt CPU time fell from 40.25/27.95 CPU-seconds to 8.72/8.82. Over late decode, 17 positions in the first pair and 15 in the second had the same physical slot order, token paths and nine native work counters. Native round trips at those positions fell by means of 48.54/43.88 ms, including 45.56/37.62 ms less host preparation. The cold-expert process reported zero kernel disk-read bytes and zero major faults during the measured bursts. Its initial worker snapshot yielded zero thread IDs, so the process measurements support whole-process CPU attribution only. `../c4-cold-expert-backing/comparison.json` and the two archived HTTP responses record the paired measurements.

## Four-row BF16 projection dispatch

The archived four-user HTTP responses report zero specialist BF16 projections and zero grouped BF16 launches on both Q8/Q8 and Q8/Q5 runs. For the four-row shape, previous RTX operator measurements put shared-weight layer-zero query and output projection speedups at 8.86× and 11.08×. In a separate narrow-projection group, grouping the shared-row kernels was 2.82× faster than the independent shared-row kernels with warm weights. These operator measurements used the fixed Mel checkpoint.

The Q5 fold is present in the release executable with SHA-256 `e8956543b952e96bbbd700a678cd457269e503635d77b8d66989dfb1087576f1`. Its filtered engine suite passed 80 tests and ignored five. The sponsored serving run measures the fold's four-user performance against the archived Q8/Q5 model, then enables five measured four-row projection shapes on the same loaded executable. The projection timing order is default, selected, selected, default after one warm burst per arm. It reads actual native dispatch counts, checks 28 FP32 heads, compares the four full natural-answer trajectories and aligns per-step expert work for both timing pairs. Process and device sampling cover the new timed bursts. `../c4-q5-fold-projections/` contains the operator selections, archived baseline counter hashes, loopback checks and sponsored job receipt.

The five selected shapes cover 336 physical BF16 projections per full-width decode step in this checkpoint. Their time summed to 209.28 ms in an earlier 506.01 ms eight-user Q8/Q8 grant. The pending four-user Q8/Q5 run records the actual specialist projection and grouped launch counts for each late grant. `../c4-q5-fold-projections/serving_summary.py` compares its measurements with the predicted 336 projections and 48 grouped launches.

The 4,608-input, 384-output expert router sits outside those five shapes. Across the 48 layers it accounted for 29.04 ms in the same eight-user capture. For its layer-zero weights and four rows, the existing shared-weight kernel matched the default FP32 output and took a median 24.58 µs versus 577.54 µs with warm weights. With evicted weights the corresponding times were 30.72 µs and 622.59 µs. `../c4-q5-fold-projections/shape-coverage.json` records the input hashes and the exact sixth dispatch rule for a subsequent four-user experiment.

## Four-user decode budget on the cold-expert placement

Across 30 late, four-token steps in each of two sponsored runs, the native round trip averaged 425.42 and 422.03 ms. Host gather preparation accounted for 39.38 and 39.91 ms. Each step uploaded an average of 3.098 GB of expert weights, including 1.773 GB through the gather path, with 249 cache misses and 1,003 upload calls. Even eliminating the entire measured preparation time would yield about 1.10× if all of that work were on the critical path.

Six times the mean starting Memra throughput of 8.39 aggregate tok/s would give 50.34 tok/s, or 79.45 ms for four tokens. Fitting the current expert traffic inside that time requires 38.99 GB/s. One earlier eight-user Q8/Q8 capture transferred 2.805 GB in 89.43 ms of active HtoD time on a single stream, or 31.36 GB/s. At that rate, reaching the four-user target would require a reduction of at least 19.57% in transfer bytes. The new four-user CUPTI replay will measure its own transfer rate, streams and overlap. `../c4-cold-expert-backing/decode-budget.json` includes the assumptions and hashes for the two HTTP captures.

## Router projection on the cold-expert placement

Sponsored job `40f0ed5a` combines the verified cold-expert placement with the optimized Q5 fold. Its five-rule control and six-rule router candidate use one model load, two warm bursts and four interleaved timed bursts. The runner checks all 28 full-vocabulary heads and the four natural answer paths against the original Q8/Q5 reference. It records the 30 late, full-width decode steps per burst, actual specialist dispatch, prompt and decode CPU counters, and a separate GPU replay of output positions 34 through 36. A Linux loopback check exercised the real Layby wire protocol and both projection configurations. The injected failures included a changed low-confidence head, a changed answer path and a missing router dispatch. `../c4-cold-router/` contains the test, package and job receipts.
