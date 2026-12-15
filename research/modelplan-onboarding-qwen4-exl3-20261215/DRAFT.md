# Causal DFlash2 on Qwen4 EXL3

`qwen4exp_ids` can use a separate RadixArk drafter in a fresh, single-GPU
greedy request. The target supplies the embedding, packed head and final
token decisions. This probe does not qualify a server route.

```sh
MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=0 \
  MEMRA_DFLASH_PREC=q4 qwen4exp_ids "$TARGET" 3 128 --dflash2 "$DRAFT" < requests.jsonl
```

Depth is 1–7 proposals, in addition to the known anchor. For example,
depth 3 evaluates four rows. The mask token at 248077 has an embedding
but cannot be sampled. The five taps `[19, 23, 27, 31, 35]` refer to
completed layers. The probe takes the next attention mixer's read of
each four-stream residual. It refuses a successor with an intervening PLE.

Only the anchor and accepted proposal inputs become draft context.
The next anchor is the target prediction following that prefix. Rewind
restores the target before appending retained taps to draft KV. A rejected
suffix must not enter the next context. A causal block may be shortened
because neither attention nor the convolution sees future rows. The default
symmetric loader still requires the full block and refuses a causal export.

## Independent drafter check

Use [RadixArk's export](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8)
and the [pinned reference](https://github.com/z-lab/dflash/blob/1a3834c3bcadca24a3b996ef102ec8dd957514a0/dflash/model.py).
The reference needs the target's layer count when `num_target_layers`
is null, even though the export supplies explicit tap IDs.

```sh
mkdir -p oracle
echo "a001a79f20a93bd911d79dacccb747e39971409926986e0372b54b3fab5e5bfd  $REFERENCE" | sha256sum -c -
echo "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f  $DRAFT/config.json" | sha256sum -c -
echo "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  $DRAFT/model.safetensors" | sha256sum -c -
CUDA_VISIBLE_DEVICES='' python tools/dflash2_oracle.py "$DRAFT" oracle/dflash2-oracle.npz "$REFERENCE" "$TARGET/config.json"
NVIDIA_TF32_OVERRIDE=0 MEMRA_DFLASH_PREC=bf16 dflash2_parity "$DRAFT" oracle --causal
```

The [fixture](draft/causal-geometry.txt) uses Transformers 5.27.0 with
81 tensors and no missing or unexpected keys. On the [RTX 5090 Laptop](draft/causal.log),
the maximum absolute error divided by the reference absolute maximum was
at most 0.000004689 over the cached window and prefixes of length 2–7.
The reduced window has 24 context rows and a 16-row window. After writing
a transient block, the test commits only three real rows over it. Selector
indices and the seven-token path must match exactly.

The [symmetric control](draft/symmetric.log) uses the same weights with
only `is_causal` changed to false and its own regenerated oracle. It passed;
the loaders rejected both [causal-as-symmetric](draft/refuse-causal.log)
and [symmetric-as-causal](draft/refuse-symmetric.log) inputs. These checks
cover the drafter on fixed inputs. End-to-end generation is compared separately
against plain target tokens and stop offsets.

## RTX 4090 results

On both targets, the Q4 DFlash2 drafter did best at three proposals.
The same binary ran all five arms, including the target's own MTP
control. Values are geometric means of decode and wall tokens/s over
16 timed requests (eight prompts in forward and reverse order).

| Arm | [Published](receipts/ada/dflash2/matched.tsv) decode / wall | [Candidate](receipts/ada/dflash2-candidate/matched.tsv) decode / wall |
| --- | ---: | ---: |
| Plain | 112.934 / 108.621 | 111.990 / 107.740 |
| DFlash2 K2 | 144.499 / 137.095 | 144.563 / 137.114 |
| DFlash2 K3 | 145.897 / 138.237 | 145.899 / 138.206 |
| DFlash2 K4 | 127.394 / 121.529 | 126.158 / 120.371 |
| MTP K2 | 166.089 / 156.258 | 165.476 / 155.708 |

K3 accepted [1,608 of 4,300](receipts/ada/dflash2/acceptance.tsv)
proposals in 1,440 rounds on the published target and
[1,630 of 4,218](receipts/ada/dflash2-candidate/acceptance.tsv)
in 1,416 rounds on the candidate. Both targets matched their own plain
token IDs and stop offsets on all 26 speed requests, including warmups,
and all 18 boundary requests at K2, K4 and K7. The K3 retrieval runs
matched plain on four requests each, including prompts of 3,049 and
14,549 tokens. The long-run logs confirm Q4 under the default setting.
These runs predate explicit TF32 override telemetry.
