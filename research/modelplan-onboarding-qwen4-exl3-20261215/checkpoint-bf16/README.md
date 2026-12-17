# Checkpoint parity on the official BF16 source, 2026-12-17

I ran `memra model verify checkpoint` against [`Qwen/Qwen4-35B-A3B@c93e56b`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), the checkpoint Transformers loads. All 33 shards matched the source SHA-256 manifest. The probe is token ids 1, 2, 3, 4, and the gate scores the last-position logits across all 248,320 vocabulary rows. **Config, TokenizerTemplate, TensorCensus, CheckpointParity and Serve pass** ([gates.txt](gates.txt), [checkpoint-parity.tsv](checkpoint-parity.tsv), [serve-gate.tsv](serve-gate.tsv), [lock](artifact.lock), [binary hashes](bins.sha256)).

| Run on one DGX Spark (GB10, 121 GiB shared) | Argmax | Max abs vs CPU oracle | Peak RSS | Wall time |
| --- | ---: | ---: | ---: | ---: |
| Transformers 5.27.1 F32, CPU, 16 / 7 / 1 threads | 5 | 0, bit-identical | 119.7 GB | 1:02 |
| Transformers 5.27.1 F32, GB10 GPU, TF32 off | 5 | 2.54e-5 | 113.6 GB | 0:40 |
| Memra `qwen4_moe_checkpoint_runner`, F32 reference executor | 5 | 2.72e-5 | 121.0 GB | 2:26 |

All three runs produce the same top 10. Against the GPU oracle, the native run differs by at most 2.91e-5 ([spread.json](spread.json)).

**The band comes from the source program.** The first run used the pack's 1e-5 band, which was set on the four-layer tiny fixture. 403 logits fell outside it, so it failed ([raw/band-1e-5/](raw/band-1e-5/)). Transformers on CPU gave the same bytes at every thread count, so a second backend was needed: Transformers' own CPU and GPU runs differ by up to 2.54e-5, and 943 of their logits are farther apart than 1e-5. As for `deepseek_v41`, the `source-weights-float32-accumulation` class band is twice the source spread: 5.1e-5 absolute, argmax required. The native run passes at 2.72e-5. The tiny gate keeps its 1e-5 band.

## Serve

`memra model verify serve` started `memra-server` (sm_121a) on the same source with this bundle's lock, waited for `/readyz` and sent one `/v1/completions` request for "Hello" with one output token. The first pass, at `beca388`, answered "," in 0.098 s ([receipts](raw/serve-beca388/)). After the prefill fix below, the gate ran again on the final head `ecc14bf`, with `memra` and `memra-server` built from a clean clone of it. It answered "," again, in 0.097 s ([response](serve-response.json), [server log](raw/memra-server.log)). The receipt binds lock `d109a561…` and the server binary `05c851ef…`.

Three attempts failed before that, and each failure led to a fix ([raw/serve-attempts/](raw/serve-attempts/)):

1. The route refused `MEMRA_REWRITE_BUNDLE`. It now checks that the bundle names `qwen4_moe`, this config and this plan, then runs the engine's own program, as the DeepSeek V4.1 and Hy4-flash routes do.
2. The GPU loader expected per-expert NVFP4 rows. It now uses the pack's fused source layout when the BF16 banks are present.
3. The process was killed during load. F32 device banks would need about 129 GB, and the BF16 n-gram table was copied into RAM. The route's `host` residency now keeps BF16 banks raw on the host and upcasts each routed expert per call, with the same values. The table is read in place from the checkpoint files, like the FP8 table.

This was one request on one GB10. The five serving cells below ran next.

## Route parity

CheckpointParity above compares the F32 reference executor with Transformers. The serving route runs a different program, and it falls outside the F32 band: same argmax and top 10, logits up to 1.74e-3 apart ([route-parity/](route-parity/)). That is why the record stays NativeReference.

## Serving cells

`tools/collect-serving-qualification.py --family qwen4_moe` ran the five cells at `043e620` against the same source and bundle. It used `memra-server` built for sm_121a from a clean clone of that commit, on one GB10 under its sparklock lease. All five passed, and `memra model qualify` accepts the [record](qualification-043e620/qualification.tsv). Context was 8,192 tokens with four sessions, temperature 0.

| Cell | What passed |
| --- | --- |
| streaming | The SSE stream matches the blocking completion token for token, with one terminal `[DONE]` |
| cache | Turn two restored exactly turn one up to its final header, 246 rows, and gave the same text as a fresh prefill of turn two. A headerless prompt extended later was not reused |
| concurrency | Four overlapped requests match their serial runs |
| cancellation | A client that left after 8 frames is logged and its slot freed. The next request matches the control |
| long_context | A 6,538-token second turn restored 6,506 rows and matches its fresh control |

The first run, at `83349b3`, failed three cells, and each failure was real. Most important, a reused turn gave different text than a fresh prefill. The route had restored from the previous prompt's end, a position a fresh prefill never splits at, so one request could run under two numeric programs. Every prefill now stops at every turn header, and restorable points sit only at headers. A restored turn therefore makes the calls a fresh prefill makes. That run also showed that the route logged no disconnect when a token send failed, and that the long fixture fell below 6,000 tokens with this tokenizer. Local paths are placeholders in three non-evidence files ([SCRUBBED.txt](qualification-043e620/SCRUBBED.txt)).

## How the runs fit in 121 GiB

An all-F32 Transformers load needs about 140 GB and failed ([log](raw/hf-all-f32-oom.log)). [The oracle script](../tools/q4_checkpoint_oracle.py) stores weights in BF16, the checkpoint dtype, and upcasts one decoder layer to F32 just before it runs. The n-gram table stays BF16, and only the rows it gathers are upcast. Upcasting BF16 to F32 is exact, so the forward reads the same values as an F32 load. On the GPU each layer moves to the device in F32, and the original BF16 tensor is restored after the layer. Both runs force Transformers' PyTorch reference kernels for the gated delta rule and the causal conv. My first GPU run used the `flash-linear-attention` Triton kernels instead. Those kernels aren't an F32 reference, and that run differed from the CPU oracle by up to 0.70, so it is excluded ([log](raw/hf-gb10-gpu-fla-kernels-invalid.log)).

The native runner loads the n-gram table as F32 with layer 1, about 76 GB. That is why it peaks at the host limit.

## Reproduce

Gather the source and every file under `tokenizer-compat/` into one directory of regular files or hard links. The CLI refuses symlinks that leave the model directory. Then run:

```sh
memra model verify checkpoint <source> --against qwen4_moe --out <bundle>
python3 tools/q4_checkpoint_oracle.py --model <source> --out <bundle>/hf-oracle.tsv --receipt hf.json
memra model verify checkpoint <source> --against qwen4_moe --out <bundle> \
  --oracle <bundle>/hf-oracle.tsv --native-runner target/release/qwen4_moe_checkpoint_runner
python3 tools/q4_checkpoint_oracle.py --device cuda-stream --model <source> --out hf-gpu.tsv --receipt hf-gpu.json
python3 tools/q4_checkpoint_spread.py <bundle>/hf-oracle.tsv hf-gpu.tsv
```

The gzip-compressed logit files are `hf-oracle.tsv.gz` (CPU), `hf-gpu-oracle.tsv.gz` (GPU) and `native-oracle.tsv.gz`. [raw/](raw/) holds the logs, oracle receipts and run scripts, with local paths replaced by placeholders.
