# DFlash2-W drafter for Inkling-2-Small: training pipeline

This directory holds the PyTorch code that trains a speculative-decoding block drafter for Inkling-2-Small (MoE: 48 layers, hidden 4608, vocab 201024, 48 q / 8 kv heads, top-8 of 384 experts).
It was tested on CPU with tiny shapes only. GPU training needs the tap shards that the engine will produce.

## Architecture

| part | definition | params (real shapes) |
|---|---|---|
| context features | 4 target taps (layer ids [5,23,41,48], 48 = post-final-norm state, as in the Mini DFlash2 integration) concatenated to 18432, then `fc` 18432->2304 and `hidden_norm` (RMSNorm) | 42.47M |
| block input | block = [x0 (anchor = last verified / bonus token), mask x7]; the frozen target embedding [201024,4608] (not trained, not saved) feeds `proj` 4608->2304 | 10.62M (+926.3M frozen) |
| trunk | 5 qwen3-style layers: hidden 2304, MLP 6912 (SwiGLU), 32 q heads / 8 kv heads x 128, q/k RMSNorm, RoPE theta 1e4. Block queries attend, without a causal mask, to the same-doc context rows in [p-2040, p) (sliding window 2048 = context + block) and to all 8 slots of their own block. Context rows go through each layer's k/v projections, as in DFlash. | 370.23M |
| DFlash2 conv | two-tap dynamic causal conv `k_t0*x_t + k_t1*x_(t-1)` inside the block, placed before and after the attention and MLP sublayers (4 per layer). k = learned base [2,d] + a correction from x_t, Linear(d -> 2d/16), with each correction shared by 16 channels. It is the identity at init. | 13.36M (inside the trunk) |
| Wavefront base readout | z = final RMSNorm(h_k) for slots 1..7; q = W_z z (512x2304); U = W_base q (32768x512); softcap 30; seed = argmax U | 1.18M + 16.78M |
| **total, default path** | | **441.28M trainable** |
| refinement head (`--refine`, off by default) | c_k = W_1[x_(k-1)] (r=256), u = silu(W_in[c;z]) (2560->512), causal slot attention (8x64, slot RoPE), 4x MLP, logits = U + W_2 RMSNorm(u) (W_2 32768x512, zero init), P=2 passes from x^(0)=argmax U | +29.6M |
| selector (`--selector`, off by default) | DFlash2: S_t(a,b) = U_t(b) + <A(a) * H(h_t), B(b)>, top-16 candidates, rank 256, greedy walk over the block | +17.4M |

Sizes, from `python model.py`:
- bf16 weights: 0.82 GiB.
- NVFP4 export: 0.23 GiB. All Linear weights are 4.5 bits each; norms and conv base kernels stay bf16.
- Frozen target embedding: 1.73 GiB in bf16. It stays with the target and is shared at serving time.

**Masked head.** The draft vocabulary is the top N=32768 ids by count of the target greedy `next` tokens in the training shards. The mask token is excluded. `d2t` (draft id -> target id) is stored sorted ascending, as in EAGLE-3, and `t2d` is its inverse (-1 = not draftable).
- Rows whose label is outside the mask are dropped from the loss.
- Those rows are counted in `oom_rate` (train) and `oom_label_rate` (eval).
- An anchor token outside the mask is still embedded through the full target embedding. The refiner and selector map it to an extra index, Vd.

**SVD init (`svd_init.py`).**
- lm_head[d2t] = U S V^T. Then W_base := U_512 S_512 and V_r := V_512 (both saved).
- At load time W_z := V_r^T · pinv(proj). `proj` (4608->2304) starts semi-orthogonal, so pinv(proj) = proj^T, and the init readout equals the target head read through the embedding projection's row space: W_base W_z proj = W_base V_r^T · (projector onto row(proj)).
- `--wz-init orth` keeps a random orthogonal W_z instead.
- Methods:
  - `full`: torch.linalg.svd. Default on GPU.
  - `gram`: fp64 eigh of AᵀA. Exact, and the default on CPU: about 1.4 TFLOP plus 1.2 GB for A in fp64.
  - `lowrank`: torch.svd_lowrank, randomized.
- Only the lm_head tensor is read from the checkpoint. `target_io.py` finds it, and the embedding, by name pattern in `model.safetensors.index.json`. It skips mtp/vision/draft tensors; an explicit name can be passed instead.

**Loss** (Wavefront Eq.11), per slot k=1..7 with weight exp(-(k-1)/4):
- With soft targets: L(s) = 0.1·CE(y_k) + 0.9·||softmax(s) - p_k||₁.
  - p_k is the top-8 target distribution restricted to the draft vocab.
  - The mass outside the given top-k, including ids outside the draft vocab, is lumped into one tail bucket for the L1 term. That gives an exact lower bound of the full L1.
- Without soft targets: plain CE on the greedy y_k.
- With `--refine`: mean over passes of L(refined) + alpha·L(U). alpha falls linearly from 1.0 to 0.3 over training.
- With `--selector`: the loss adds a CE over the 16 candidates. The previous slot's label is teacher-forced as the predecessor, and the label is forced into the candidate set.

**Labels.** Slot k of anchor p has label `next[p+k-1]`, the target greedy token given the data prefix.
- If the shards are target-generated (ids[i+1] == next[i]), this is exactly the greedy chain.
- Otherwise `eval_accept` stops counting after the first position where the data leaves the greedy chain.

## Second architecture: DSpark-seeded DFlash2-W (`--arch dspark_w`) and the shipped DSpark baseline

`dspark.py` is a torch port of the DSpark drafter shipped with the target (`mtp.safetensors`, 84 BF16 tensors, 1.71B params).
Its semantics follow oMLX (`omlx/patches/inkling2/dspark.py` + `omlx/speculative/dflash/drafter.py`), the only runnable implementation here; oMLX took it from the vLLM image.
`tests/test_dspark.py` replays a fixture produced by the real oMLX code (`tests/fixtures/make_omlx_dspark_fixture.py`, MLX on CPU, fp32, tiny config): proposals equal, per-step logits within 1e-6.

**What DSpark does** (block of anchor p, K = 8):
- Context: 8 target taps per row j < p, layers [5,11,17,23,29,35,41,48]. 5..41 = the partial block sum entering that layer, 48 = the final-norm output (gen_taps plan tap indices 0..7).
- Per-layer tap mixing. `fuse_weight` [6,8] holds softmax logits over the 8 taps. Row i (0..4) belongs to drafter layer i; row 5 belongs to the Markov head.
  - Layer i's context = RMSNorm_{`layers.i.dflare_norm`}(Σ_t softmax(fuse_weight[i])_t · tap_t).
  - That context feeds the layer's own `k_proj_ctx` / `v_proj_ctx`, with `k_norm_ctx` on the keys. The block rows use `k_proj`/`v_proj`/`k_norm`.
- Block input:
  - Slot 0 is `embed_norm(embed[anchor])`. Inkling applies an RMSNorm (`model.llm.embed_norm.weight`) to token embeddings, and DSpark shares that path.
  - Slots 1..7 are `mask_embed` (a trained vector, not a token).
- Trunk: 5 Qwen3-style pre-norm layers. q/k RMSNorm, RoPE theta 1e6 on absolute positions, 48 q / 8 kv heads x 128, SwiGLU 18432.
  - Block queries attend, non-causally, to all 8 block rows and to the newest `sliding_window - 1` = 1023 context rows.
  - oMLX applies that window to every layer, including layer 2, which the config does not list as local (see uncertainties).
- Draft rows are the final-normed slots 1..7. The anchor row does not propose (`sample_from_anchor` = false).
- Markov head (`rnn_hidden`, rank r = 256) runs greedy, left to right. Start: prev = anchor, state = 0, f = RMSNorm_{`markov_head.dflare_norm`}(mix of row p-1's taps with softmax(fuse_weight[5])). Each step k:
  ```
  g = rnn_proj([state, markov_w1[prev], z_k, f])                       # 2r + 2H = 9728 -> 3r
  state = σ(g0)·state + (1-σ(g0))·tanh(g1);   latent = tanh(g2)
  logits = softcap30(unembed·z_k + unembed·hidden_out(latent));  ids >= unpadded_vocab -> -inf
  prev = argmax(logits)
  ```
  So the proposal reads the full 201K target unembed (`model.llm.unembed.weight`, untied) twice per slot. oMLX folds `unembed @ hidden_out` into a [V, 256] matrix, which is the same math.

**dspark_w**:
- Trunk = DSpark's layers, `fuse_weight`, dflare norms, ctx projections, `mask_embed`, the embedding input path (frozen target embed + embed_norm) and the final norm, all loaded from `mtp.safetensors`.
- The Markov head (6 tensors) is dropped, and so is row 5 of `fuse_weight`, which is kept in the checkpoint but gets zero gradient.
- Readout = the Wavefront rank-512 masked base readout: `U = W_base W_z z`, W_z [512,4608], W_base [32768,512]. `svd_init.py` runs unchanged on `unembed[d2t]`.
  - With hidden = 4608 there is no projection, so W_z := V_r^T directly. At init, U is DSpark's base logits restricted to the draft vocab at rank 512, without the Markov bias.
- The draft vocab, loss and labels are as above. `--refine` / `--selector` work too. There is no DFlash2 conv.

| | params |
|---|---|
| shipped DSpark | 1711.71M (layers 1651.58M, of which ctx projections 47.19M; Markov head 60.12M) |
| dspark_w | 1670.72M (layers 1651.58M + W_z 2.36M + W_base 16.78M) |

**Taps (T = 8).**
- `gen_taps.py` must request plan taps `[0,1,2,3,4,5,6,7]` (layers 5,11,17,23,29,35,41,48) in the engine dump request. Shards then carry `taps` [N,8,4608] + `tap_scale` [N,8].
- Please also write the safetensors metadata `tap_layers="5,11,17,23,29,35,41,48"` (`data.write_shard(..., tap_layers=...)` does).
- One set of 8-tap shards serves both archs. The 4-tap DFlash2-W reads slots [0,3,6,7] automatically: by layer id from the metadata, or else by the DSpark order. `--taps-layout 0,3,6,7` overrides.
- Existing 4-tap shards cannot feed DSpark.
- DSpark anchors need at least one same-document context row, because the Markov head reads row p-1. The sampler enforces it for the dspark archs.

**Memory (dspark_w, real shapes, `python dspark.py`)**:

| | batch 2 | batch 4 |
|---|---|---|
| weights + grads + AdamW (fp32, 1.67B) | 24.9 GiB | 24.9 GiB |
| taps | 0.84 | 1.69 |
| one checkpointed layer recompute (pessimistic attention) | 1.79 | 3.59 |
| logits | 0.44 | 0.88 |
| frozen embedding on GPU + CUDA ctx | 2.3 | 2.3 |
| **total** | **~30.3 GiB** | **~33.4 GiB** |

- This fits a 96 GB RTX PRO 6000. Run it when the mel engine is not holding its ~51 GB (one heavy job at a time).
- There is no 8-bit optimizer option. bitsandbytes is not a dependency, and fp32 AdamW fits.
- The baseline eval holds the bf16 DSpark (3.4 GB) plus embed and unembed (3.7 GB).

**Commands (box)**:
```bash
cd research/inkling2-small-dflash2w
T=/path/to/mel/Inkling-2-Small          # holds config.json (mtp_config), the index, mtp.safetensors
python check_mtp.py --target $T --show-fuse --list            # header census: every mtp tensor -> parameter; CENSUS OK

# (a) shipped DSpark acceptance (full vocab, Markov head; also reports "no_markov")
python eval_accept.py --dspark-baseline --target $T --data /data/workspace/bench/taps8/eval \
    --batches 64 --batch 2 --seg-len 4096 --anchors 64
#    variant: --global-ctx 4095 (layer 2 sees the whole same-doc context; compare AL to settle the window question)

# (b) DSpark-seeded DFlash2-W
python svd_init.py --target $T --data /data/workspace/bench/taps8/train --out init_v32k_r512.safetensors --n 32768 --rank 512
python train.py --arch dspark_w --target $T --data /data/workspace/bench/taps8/train --init init_v32k_r512.safetensors \
    --out runs/dspark_w --steps 20000 --batch 2 --grad-accum 4 --seg-len 4096 --anchors 64 \
    --lr 3e-4 --trunk-lr-mult 0.3 --freeze-trunk-steps 500 --grad-ckpt --workers 4 --save-every 500 \
    --eval-data /data/workspace/bench/taps8/eval --eval-every 1000 --eval-at-start
#    --mtp PATH if mtp.safetensors is not in $T; --resume continues; --trunk-lr-mult 1 = plain full fine-tune
python eval_accept.py --ckpt runs/dspark_w/last.pt --data /data/workspace/bench/taps8/eval --batches 64
python nvfp4.py --ckpt runs/dspark_w/last.pt --out dspark_w.nvfp4.safetensors
```
- The lr values are a starting point and are untuned.
- `--eval-at-start` logs the AL of the SVD-initialized readout on the DSpark trunk before any update.

**Target tensors.** `target_io` now also matches `model.llm.embed.weight` (embed), `model.llm.unembed.weight` (lm_head) and `model.llm.embed_norm.weight`. `--embed-name`, `--lm-head-name` and `--embed-norm-name` override them.

## Data contract (engine -> trainer)

Each shard is one safetensors file. Rows are consecutive token positions.

| key | dtype / shape | meaning |
|---|---|---|
| `taps` | uint8 (fp8-e4m3 bits) or F8_E4M3 [N,T,4608] + `tap_scale` f32 [N,T]; or bf16 [N,T,4608]; T = 4 (layers [5,23,41,48]) or 8 (layers [5,11,17,23,29,35,41,48], needed by DSpark / dspark_w) | target hidden states at those layers (48 = after the final norm) for the token at row i; fp8 value = fp8 · tap_scale, tap_scale = absmax/448 per row and tap. Optional metadata `tap_layers` names the layer of each slot |
| `ids` | int32 [N] | input token at row i |
| `next` | int32 [N] | target greedy next token after row i |
| `doc` | int32 [N] | document id; documents are contiguous |
| `topk_ids`, `topk_p` | int32 [N,8], f16 [N,8] | optional target top-k soft targets for the token after row i |

`data.write_shard` is a reference writer for this format.

Each training sample is:
- a segment of `--seg-len` rows (default 4096) taken from one shard;
- up to `--anchors` anchors (default 64) whose block of 8 rows stays inside one document;
- for each anchor, a full same-document context window [p-2040, p) that lies inside the segment.

One forward pass shares the context rows across all anchors. A mask keeps each block from seeing anything at or after its anchor, other documents, or other blocks.

## Memory (real shapes)

Training setup: AdamW with fp32 master weights and states (16 B/param = 6.58 GiB), bf16 autocast, `--grad-ckpt`, batch 2 x 4096 rows x 64 anchors. The numbers come from `model.memory_report`, which takes a pessimistic view of attention.

| item | GiB |
|---|---|
| weights + grads + AdamW states (441M) | 6.58 |
| taps batch (fp8 + bf16 dequant) | 0.42 |
| context fc activations | 0.11 |
| one checkpointed layer recompute (repeated K/V over 4608 keys, worst case for scores, MLP) | 0.99 |
| logits (896 rows x 32768, fp32 + log-softmax + grads) | 0.44 |
| CUDA context | 0.59 |
| **total with `--embed-device cpu`** | **~9.1** |
| total with the frozen embedding on the GPU | ~10.9 |

To train on a 12 GB GPU, use `--grad-ckpt --embed-device cpu`. The embedding gather then runs on the host, about 0.1 MB per step.

If that is still too tight, lower `--seg-len` or `--anchors` and raise `--grad-accum`. `--refine` and `--selector` add about 0.75 GiB of states.

## Commands

```bash
# env (CPU, for tests): python3.12 -m venv venv && venv/bin/pip install torch safetensors numpy pytest
cd research/inkling2-small-dflash2w
python model.py                                   # param + memory report for real shapes

# 1. masked vocab + rank-512 base from the target lm_head
python svd_init.py --target /path/Inkling-2-Small --data /data/taps/train --out init_v32k_r512.safetensors \
    --n 32768 --rank 512                           # --method full|gram|lowrank, --lm-head-name to override

# 2. train (12 GB GPU)
python train.py --data /data/taps/train --target /path/Inkling-2-Small --init init_v32k_r512.safetensors \
    --out runs/dflash2w --steps 20000 --batch 2 --grad-accum 4 --seg-len 4096 --anchors 64 \
    --lr 6e-4 --grad-ckpt --embed-device cpu --workers 4 --save-every 500 \
    --eval-data /data/taps/eval --eval-every 1000
#    resume after interruption: add --resume (reads runs/dflash2w/last.pt)
#    options: --refine, --selector, --no-conv, --wz-init orth, --config '{"draft_vocab": 65536}'

# 3. offline acceptance length, bf16 and NVFP4 fake-quant
python eval_accept.py --ckpt runs/dflash2w/last.pt --data /data/taps/eval --batches 64

# 4. NVFP4 export (+ .json layout next to it)
python nvfp4.py --ckpt runs/dflash2w/last.pt --out dflash2w.nvfp4.safetensors

# tests (CPU, tiny shapes: hidden 64, vocab 1000, 2 layers; 35 tests, ~6 s)
python -m pytest -q tests
# regenerate the oMLX DSpark parity fixture (needs an oMLX checkout + venv with mlx; runs MLX on CPU)
#   cd <omlx checkout> && .venv/bin/python <this dir>/tests/fixtures/make_omlx_dspark_fixture.py <this dir>/tests/fixtures
```

## NVFP4

- Element: E2M1. Each 4-bit code is sign<<3 | magnitude index, and the index maps to {0, .5, 1, 1.5, 2, 3, 4, 6}. Rounding is to nearest with ties to even; values beyond 6 saturate.
- Block scale: one FP8-E4M3 scale per 16 consecutive input elements, amax/6/global.
- Tensor scale: one FP32 scale per tensor, global = amax/(6·448).
- Export follows ModelOpt naming:
  - `.weight`: uint8 [out, in/2], low nibble = even column;
  - `.weight_scale`: F8_E4M3 [out, in/16], row-major, not swizzled;
  - `.weight_scale_2`: f32 [1].
- The layout JSON is stored in the safetensors metadata and in `<out>.json`. `d2t`/`t2d` are included.
- `eval_accept.py` runs every drafter Linear, W_z and W_base included, with NVFP4 fake-quantized weights. Activations stay bf16.
- On Gaussian weights the round-trip relative RMSE is 0.095.

## Uncertainties / choices

- **DFlash2 conv and selector.** Their exact formulas follow the public DFlash2 blog post (conv formula, "every 16 channels share one correction", the selector score). Initialization, the conv projection shape and the selector training loss are my choices.
  - The selector applies the softcap after the bilinear correction, matching `selector_softcap_mode=after_correction` in the Mini config.
  - The blog quotes 16.5M conv params for Mini; this implementation has 13.36M, so the hidden detail differs.
- **Wavefront.** arXiv 2611.31638 was not reachable from here. Eq.3-11 are implemented as written in the task spec. Refinement MLP width (4x), passes (2), and training each pass on the previous pass's argmax are my choices.
- **Embedding projection** (target embedding 4608 -> 2304, learned, semi-orthogonal init) replaces DFlash's shared embedding. The mask token uses the target embedding row 200056.
- **Context.** Block positions are absolute token positions (RoPE) and continue the context positions. The context is not processed by the drafter layers, as in DFlash.
- **Taps format.** Tap 48 is assumed to be the post-final-norm hidden state, the convention of the Mini SGLang integration. fp8 taps are assumed to dequantize as fp8 · tap_scale.
- **Draft vocab ties** go to the lower id. If fewer than N ids appear in the data, unseen ids fill the rest so the shape stays fixed.
- **DSpark: global layer window.**
  - oMLX gives every DSpark layer the same 1023-row window, including layer 2, which is not in `local_layer_ids` [0,1,3,4]. Training-time (vLLM/SpecForge) semantics may give layer 2 the full context.
  - The default follows oMLX. `--global-ctx N` (eval) and `--config '{"global_ctx": N}'` (train) give the global layer N rows.
  - The baseline AL under both settings is the cheapest way to tell which one the weights were trained for.
  - Also open: whether a local window counts the block rows, and whether it is per query (oMLX `query_windows` is off).
- **DSpark taps.** The engine's 8 taps must match oMLX's definition: rows 5..41 = the partial block sum h entering layer i (Inkling's attention-residual stream before that layer), 48 = the final-norm output. The 4-tap shards used the same plan, so this should hold. The tests do not check it.
- **DSpark numerics.** oMLX stores the softmax tap mixtures and the folded `unembed @ hidden_out` in bf16 and runs the draft layers as 8-bit affine. This port computes them from the bf16 weights under autocast, so baseline AL can differ from oMLX serving by rounding.
- **Memory numbers** are estimates. Measure on the box: the SDPA backend chosen for a boolean mask with repeated GQA heads decides the attention term.
