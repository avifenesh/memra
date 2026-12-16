# Testing verifier changes together

The [three separate experiments](ADA.md#making-the-same-verification-cheaper) all reduced verification time. They overlap: for example, fusing the convolution removes copies that graph replay used to launch. I built a four-way probe to measure how much work remains. **There is no combined GPU result yet.** The probe is off by default. It does not qualify an engine or a serving route.

## Four paths through one binary

For a single SM89 GPU, build `memra-engine` with `MEMRA_CUDA_ARCH=89`. Use the [published checkpoint](README.md#artifacts), mapped n-grams, a BF16 trunk, Q8 KV and index, full vocabulary and no TF32 override. Start Tether and MTP in separate processes. The [probe](../../crates/memra-engine/src/bin/qwen4exp_ids.rs) takes the [same input format](TETHER.md) with two optional boolean fields:

| `verify_graph` | `verify_fusions` | Target verifier |
|---|---|---|
| false | false | Original eager |
| true | false | Graph, original kernels |
| false | true | Fused convolution and paired gate/up, eager |
| true | true | Same two fusions inside and outside the graph |

The graph caches one set of scratch buffers per verification width per request. It runs the first occurrence eagerly. The second occurrence records and launches 11 segments spanning 29 layers. The remaining layers, input gathers, final ring writes, drafter and rejection decision stay eager. Changing probe mode after capture is an error.

The [capture check](../../crates/memra-engine/src/qwen4exp_gpu/verify_graph.rs) counts actual convolution, gate/up and scan symbols per segment. It rejects host copies and allocation nodes. In multi-row mode the fused convolution saves its own history and the scan writes its own snapshots, so a valid capture has **zero** copy nodes. With single-step scans, it needs one device copy per retained prefix per captured layer. The first launch after capture is already represented in the host dispatch counters. Only subsequent launches add replayed work.

## Checks before timing

```sh
export MEMRA_CUDA_ARCH=89
cargo build --locked --release -p memra-engine --bin qwen4exp_ids \
  --bin qwen4exp_real_gate --bin tether_parity
cargo test --locked -p memra-engine --lib --bin qwen4exp_ids --bin qwen4exp_real_gate
python3 research/modelplan-onboarding-qwen4-exl3-20261215/tools/ada_stack_contract.py
```

Run those commands at the repository root. The [CPU contract](tools/ada_stack_contract.py) uses transformed historical controls. It checks scheduling, rejects missing or miscounted work and deliberately corrupts the replay records. Its synthetic counts and logits cannot measure performance or demonstrate a GPU match.

On the device, `qwen4exp_ids --verify-conv-gate` and `qwen4exp_ids --verify-glu-gate` exercise the isolated rewrites. The four `qwen4exp_real_gate` modes are `--rewind-bit-replay`, `--rewind-bit-replay-graph`, `--rewind-bit-replay-fusions` and `--rewind-bit-replay-stack`. Pass the [61-round pattern](ada-1216/verify-graph/replay/pattern.csv) to each with `--spec-k 8`. Check `gdnmt=0` and `gdnmt=1` separately. Each run must match single-step execution on all 248,320 logits at every one of 218 retained positions. The external hidden golden is a separate, unresolved 9/10 comparison.

The [campaign driver](tools/ada_stack.py) pins the specific probe binaries. Its primary comparison is the combined path against graph alone. Tether K4 uses cumulative confidence 0.35 and loads no MTP weights. MTP K3 uses a per-step 0.35 threshold. Each process primes 24 requests before measuring four orders across 16 short and 14 historical requests. Match output IDs and stops to the frozen plain controls and compare round boundaries, widths and acceptances within each drafter. Include capture time. Repeat three times, increasing to five if either spread exceeds 0.5% or the effect is within twice the combined spread. A win needs a positive paired median and a positive lower 95% prompt-clustered bound on both panels.
