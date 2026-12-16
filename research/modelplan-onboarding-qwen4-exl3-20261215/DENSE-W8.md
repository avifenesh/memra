# Dense projection memory in the Qwen4 EXL3 probe

The [24 GB EXL3 checkpoint](README.md#artifacts) keeps the experts and vocabulary head packed. Some fixed projections still occupy BF16 buffers. I added an **opt-in arithmetic experiment** to measure what happens when the target keeps those projections in Q8_0 and multiplies them by Q8_1 activations during decode. **No native GPU qualification, speed result or quality result for this path yet.**

## What the switch changes

`--exl3-dense-w8` replaces the BF16 buffers for GDN and QSA input/output projections and the shared expert's gate/up and down projections. Each layer has four buffers. The input stack has four windows in each of 30 GDN layers and three in each of 10 QSA layers. Output, shared gate/up and shared down add four more windows per layer. That gives 160 buffers and 310 windows. The [conversion](../../crates/memra-engine/src/qwen4exp_gpu/dense_w8.rs) checks the counts and retains one 256-byte registry key per buffer.

The expected payload reduction is `2,818,048,000 − (2,818,048,000 / 64 × 34 + 160 × 256) = 1,320,919,040` bytes, about 1.23 GiB. Compare the **used** device pool before and after conversion. This equation does not predict peak loading memory or allocator reservations. The loader first needs room for the BF16 target. At prefill widths of 64 or more the executor can rebuild temporary BF16 rows from the quantized values. Those rows no longer contain the original BF16 weights.

The router, indexer, hyperconnections, n-gram table, routed banks, vocabulary head and drafter weights keep their previous representations. The probe uses one model per process, one stream and no graph capture or lazy W8 mirrors. Do not compare a W8 speculative continuation to BF16 plain decoding as a test of rollback. First check against W8 single-step execution.

## Run the checks

At the repository root, build for an Ada GPU. Set `TARGET` to the published model and `DRAFT` to the [Tether v4 export](TETHER.md). The CPU contract needs Python 3.11+, NumPy and `tokenizers`. It checks the parser with synthetic counters and archived BF16 replay geometry.

```sh
export MEMRA_CUDA_ARCH=89
cargo build --locked --release -p memra-engine --bin qwen4exp_ids --bin qwen4exp_real_gate
cargo test --locked -p memra-engine --lib --bin qwen4exp_ids --bin qwen4exp_real_gate
lane=research/modelplan-onboarding-qwen4-exl3-20261215
python3 "$lane/tools/ada_dense8_contract.py"
```

For a single GPU, set `GOLDENS` to the ten-token hidden reference directory. Use the [original rewind pattern](tether/prefix/replay/pattern.csv) and a fresh output directory. Run both recurrent scan configurations under the GPU lease.

```sh
unset NVIDIA_TF32_OVERRIDE
export MEMRA_Q4E_PREFILL_CHUNK=128
export MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0
out=$(mktemp -d)
for mt in 0 1; do
  MEMRA_Q4E_SEAMS="$MEMRA_Q4E_SEAMS,gdnmt=$mt" target/release/qwen4exp_real_gate \
    "$TARGET" "$out" --label "w8-mt$mt" --diet-at-load --ngram-mapped \
    --exl3-trunk-bf16 --exl3-dense-w8 --goldens "$GOLDENS" \
    --rewind-bit-replay "$lane/tether/prefix/replay/pattern.csv" --spec-k 8
done
```

Require 166 retained rows over 45 rounds with zero differences across the full 248,320 logits in each run. The separate external hidden reference comparison is still unresolved on the original control. In the receipts check `dense_w8`, `dense_plain`, `dense_dispatch` and `dense_pool_bytes`. A valid run must show zero lazy bytes, lower live allocation and actual packed one-row and multi-row launches.

Then run independent processes with [the JSONL request format](TETHER.md). Use the same `name`, `kind`, `ids` and `limit` for each input. Set `cutoff` to zero in `plain.jsonl` and 0.35 in `guarded.jsonl`. Keep the switch last.

```sh
export MEMRA_Q4E_EXL3_TRUNK=bf16
target/release/qwen4exp_ids "$TARGET" 0 128 --exl3-dense-w8 < plain.jsonl > "$out/plain.jsonl"
target/release/qwen4exp_ids "$TARGET" 3 128 --exl3-dense-w8 < guarded.jsonl > "$out/mtp.jsonl"
target/release/qwen4exp_ids "$TARGET" 4 128 --tether "$DRAFT" --exl3-dense-w8 \
  < guarded.jsonl > "$out/tether.jsonl"
```

Check IDs, stop offsets and processed counts against plain. Tether must report `mtp_loaded=false` and reuse the target head. Each `dense_w8` sample counts packed windows by input width, beginning at one, and counts rebuilt windows separately.

The [screen driver](tools/ada_dense8_screen.py) expects the original evaluation fixtures, which are not distributed here. It checks 100 requests per process, including 40 math and two retrieval cases, then scores 120 choices and 288 nested text prefixes with 12 fresh sentinels. Compare those scores to the matched BF16 controls, resampling whole documents within each domain. Single-process screen timings are diagnostic. A speed claim needs a separate interleaved comparison in both orders, with three launches per arm and five if spread exceeds 0.5% or the gap is within twice the combined spread.
