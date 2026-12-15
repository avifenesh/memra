# Tether v4 on Qwen4 EXL3

The single-GPU greedy probe accepts the [pinned Tether v4 export](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether/tree/c394ae253056d411d9d504c40720f21747ad2074)
with either [EXL3 target](README.md#artifacts). Build `qwen4exp_ids` and
`tether_parity` from `memra-engine` for the GPU in use.

```sh
export MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0
qwen4exp_ids "$TARGET" 3 128 --tether "$DRAFT" < requests.jsonl
```

Each JSON line has `name`, `kind`, `ids` (prompt token IDs) and `limit`
(new-token budget). Every request starts with fresh state. Depth 3 means
three proposals and four target rows. Tether supports 1–8 proposals. Its
first slot predicts the successor of the known bonus token, whereas
[DFlash2](DRAFT.md) uses row zero for the bonus itself.

## State and memory

The last committed input at position `p` supplies the four-stream residual.
Its target prediction supplies the bonus embedding. The bonus PLE lookup
uses the last two committed inputs, with EOS padding and segment resets.
Queries start at `p`. Each cross-attention layer reads the first 16 and
latest 1,008 target KV rows through `p`, with no duplicates. Recurrent
reads map adjacent value heads `2g, 2g+1` to native heads `g, g+16`.

The target verifies the bonus and proposals in one pass. A mismatch
retains the bonus and matching proposal inputs, then rolls back recurrent
state and convolution histories. The mismatch prediction becomes the next
bonus. No draft KV cache is allocated. The five pairs of target layers
are `(10,11)`, `(18,19)`, `(26,27)`, `(34,35)` and `(38,39)`, recurrent first.

The 143 tensors include 393,019,392 BF16 projection parameters, 270,368
parameters expanded to F32, and two BF16 selector tables on the host.
With two normalization vectors the device allocation is 787,128,960 bytes,
excluding workspaces and target storage. The host tables use 254,279,680
bytes. The probe uses the target's full packed head with generation padding
masked. It does not load MTP alongside Tether.

## Reproduction

The portable PyTorch check needs only the public config and weights.
The exporter verifies both hashes. An optional third argument names a
directory containing the original training module `qwen4_tether.py`;
that file is hash-checked and is not part of the Hugging Face export.
Run from the repository root with fresh output directories:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 python tools/tether_oracle.py "$DRAFT" oracle
tether_parity "$DRAFT" oracle
tether_parity "$DRAFT" --capture "$TARGET" capture
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 python tools/tether_oracle.py "$DRAFT" replay --capture capture
```

The [synthetic reference](tether/synthetic.json) uses 1,067 positions and
eight slots. Each prefix must reproduce the selector path exactly. The
maximum absolute error divided by the reference absolute maximum must be
at most `1e-5` separately for each layer, normalized selector input and
pre-head state. The [RTX 5090 Laptop check](tether/sm120a.log) reached
`1.77e-6` or less across all widths against the training implementation.
The [portable check](tether/portable-sm120a.log) reached `1.65e-6` or less.

The second check wraps a 256-row residual ring, verifies nine inputs,
keeps two ending in EOS and discards seven. PyTorch reads the dequantized
target KV, undoes native recurrent head ordering, checks the bonus PLE
indices, and recomputes all five layers. For the selector it uses the
captured target logits. All eight proposals matched on both
[published](tether/published.json) and [candidate](tether/quality-443.json)
targets. Worst feature errors were `5.08e-7` and `6.52e-7` respectively.
Those numbers use the training implementation. The portable version
matched its paths on all three fixtures. Its worst errors against CUDA
were `5.55e-7` on [published](tether/published-portable.json) and
`5.74e-7` on [candidate](tether/quality-443-portable.json) inputs.
This comparison tests the drafter on target state. It does not independently
qualify the target, packed head or serving path.

On the published checkpoint, [13 boundary cases](tether/boundary.json)
covered budgets 1–12 and 23, one-token prompts, EOS resets and lengths
around 16, 128 and 1,024 tokens. Both depth 3 and depth 8 matched plain
tokens and stop offsets with Q8 KV/index and again with F32 KV/index.
The BF16 trunk was common to both cache settings.

The [campaign](tools/ada_tether.sh) checks continuations and stop offsets
against plain generation, times the warmed suite at multiple depths and
compares the same binary's MTP2 control. Run it under the GPU lease with
the input kits described in the [main report](README.md). The
[checksums](tether.sha256) cover the reference summaries, build digests,
and manifests for regenerating the raw arrays.
