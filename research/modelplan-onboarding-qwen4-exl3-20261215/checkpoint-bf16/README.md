# Checkpoint parity on the official BF16 source, 2026-12-17

I ran `memra model verify checkpoint` against [`Qwen/Qwen4-35B-A3B@c93e56b`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), the checkpoint Transformers loads. All 33 shards matched the source SHA-256 manifest. Config, TokenizerTemplate and TensorCensus pass, as recorded in [gates.txt](gates.txt) and the [lock](artifact.lock). The gate scores the last-position logits for token ids 1, 2, 3, 4 across all 248,320 vocabulary rows.

| Side | Program | Peak RSS | Wall time |
| --- | --- | ---: | ---: |
| Oracle | Transformers 5.27.1, PyTorch 2.14.0, F32 on the GB10 CPU, 16 threads | 119.7 GB | 1:02 |
| Native | `qwen4_moe_checkpoint_runner`, F32 reference executor, one layer resident at a time | 121.0 GB | 2:26 |

**Result: CheckpointParity fails the pack band.** Both sides pick token 5 and produce the same top 10. The maximum absolute difference is 2.72e-5 and the mean is 3.47e-6. With the band at `1e-5 + 1e-5·|ref|`, 403 of 248,320 logits fall outside it ([checkpoint-parity.tsv](checkpoint-parity.tsv), [spread.json](spread.json)). The smallest equal atol and rtol that would pass is 1.80e-5. That band came from the four-layer tiny fixture.

**The band stays at 1e-5 for now.** The procedure sets a band from the source program's spread between two backends, never from the native result. The Transformers forward was bit-identical at 16, 7 and 1 CPU threads (SHA-256 `3229e959…` for all three), so it measured no spread. A GB10 GPU run ran out of memory, because the GB10's 121 GiB is shared between CPU and GPU ([log](raw/hf-gb10-gpu-oom.log)). The open measurement is Transformers F32 on a GPU that holds the BF16 weights, with the n-gram table on the host, compared with this CPU oracle.

## Two storage choices

An all-F32 Transformers load needs about 140 GB and failed on the 121 GiB host ([log](raw/hf-all-f32-oom.log)). [The oracle script](../tools/q4_checkpoint_oracle.py) stores weights in BF16, the checkpoint dtype. Before each decoder layer runs, it upcasts that layer's parameters to F32, then restores BF16 afterwards. The n-gram table stays BF16, and only the rows it gathers are upcast. BF16 → F32 → BF16 is exact, so the forward reads the same values as an F32 load. Embeddings, the head, the exit mixer and buffers outside the decoder layers stay F32 throughout.

The native runner loads the n-gram table as F32 with layer 1, about 76 GB. That is why it peaks at the host limit.

## Reproduce

Gather the source and every file under `tokenizer-compat/` into one directory of regular files or hard links. The CLI refuses symlinks that leave the model directory. Then run:

```sh
memra model verify checkpoint <source> --against qwen4_moe --out <bundle>
python3 tools/q4_checkpoint_oracle.py --model <source> --out <bundle>/hf-oracle.tsv --receipt hf.json
memra model verify checkpoint <source> --against qwen4_moe --out <bundle> \
  --oracle <bundle>/hf-oracle.tsv --native-runner target/release/qwen4_moe_checkpoint_runner
python3 tools/q4_checkpoint_spread.py <bundle>/hf-oracle.tsv <bundle>/native-oracle.tsv
```

`hf-oracle.tsv.gz` and `native-oracle.tsv.gz` are the scored logit files, gzip-compressed. [raw/](raw/) holds the logs, oracle receipts and run script, with local paths replaced by placeholders.
