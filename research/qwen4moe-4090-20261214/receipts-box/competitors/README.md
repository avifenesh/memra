# Competitor engines on hw-4090-1214 (prepared 2026-12-14, NOT run)

Nothing here has touched the GPU. No server, bench or CUDA test was started.
Builds ran under nice -n 19, -j 4 / MAX_JOBS=4, CUDA arch sm_89 only.

## 1. llama.cpp

- Source: /data/workspace/llama.cpp, ggml-org/llama.cpp master
  commit 77e37107f83fe5f03ec103d2b0dbb3e29a101185 (2026-12-14, b13259-13-g77e37107f, "version: 1.1.1-dev (build 13272)")
- Build:
  cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
  cmake --build build -j 4 --target llama-server llama-bench
  (CUDA 13.2 nvcc, GCC 14.2; libggml-cuda.so holds sm_89 only; FA kernels for q8_0/q8_0 K/V are in the default GGML_CUDA_FA_QUANTS)
  Binaries: /data/workspace/llama.cpp/build/bin/llama-server, llama-bench (shared libs in the same dir)
  Logs: /data/workspace/llama-cmake.log, /data/workspace/llama-build.log
- Qwen4 support: HF model_type qwen4_moe (Qwen4MoeForConditionalGeneration) maps to llama.cpp arch "qwen4exp"
  (conversion/__init__.py, conversion/qwen4exp.py; runtime src/llama-arch.cpp LLM_ARCH_QWEN4EXP, graph src/models/qwen4exp.cpp).
  The GGUF header says general.architecture = qwen4exp. There is no literal "qwen4_moe" arch name in llama.cpp.
- Model: /data/models/gguf-nvfp4 (HF Avifenesh/Qwen4-35B-A3B-NVFP4-MTP-GGUF @ d4f192729ee950ed90ce04a74d0ae70f7040e70d)
    Qwen4-35B-A3B-NVFP4-Q6K.gguf            20,664,246,208 B  (model; card's choice for running with the MTP head)
    Qwen4-35B-A3B-ngram-table-Q8_0.gguf     21,760,490,368 B  (n-gram table, required, loaded with --ple, stays in system RAM)
    mtp-Qwen4-35B-A3B-NVFP4-Q4K.gguf         1,349,876,640 B  (MTP draft head)
    README.md                                        9,095 B
  Not downloaded: NVFP4-Q8.gguf (21.2 GB, no-draft variant), mtp Q8 head (1.6 GB), mmproj (0.9 GB, vision, not needed).

### Launch (OpenAI-compatible, port 30000, model id qwen4) -- DO NOT RUN until the GPU is free

Card's MTP recipe, with 2 slots x 40960 tokens (81920 total KV, unified as the card uses -kvu):

    cd /data/workspace/llama.cpp && ./build/bin/llama-server \
      -m /data/models/gguf-nvfp4/Qwen4-35B-A3B-NVFP4-Q6K.gguf \
      --ple /data/models/gguf-nvfp4/Qwen4-35B-A3B-ngram-table-Q8_0.gguf \
      -ngl 999 -fa on -c 81920 -np 2 -kvu -ctk q8_0 -ctv q8_0 \
      -ot per_layer_token_embd=CPU --jinja \
      -md /data/models/gguf-nvfp4/mtp-Qwen4-35B-A3B-NVFP4-Q4K.gguf --spec-type draft-mtp \
      -ngld all -ctkd q8_0 -ctvd q8_0 -ub 256 --spec-draft-n-ubatch 64 \
      --alias qwen4 --host 127.0.0.1 --port 30000

Notes:
- With -kvu one 81920-token pool is shared, so one request may grow past 40960. For a hard 40960 per slot drop -kvu
  (then -c 81920 -np 2 gives exactly 40960 per slot). If "context 40960" means the total, use -c 40960.
- Card's optional accuracy flag: env GGML_CUDA_MMQ_PREC=q8 (8-bit activations in prompt processing; closer to BF16, slower long prefill).
- RAM: the n-gram table is 21.8 GB and the box has 24 GB RAM (card says 60 GB was enough). Keep mmap on (default; never --no-mmap);
  expect page-cache pressure / disk reads for the table.
- llama-bench: /data/workspace/llama.cpp/build/bin/llama-bench (same -m/--ple/-fa/-ctk/-ctv flags).

## 2. ExLlamaV3 + TabbyAPI

- exllamav3: /data/workspace/exllamav3, turboderp-org/exllamav3 v1.7.4, commit 813d9d3f13379770e260b9178a465fcb75ddf6fc (2026-12-13)
  Installed into venv /data/workspace/exl3-venv (Python 3.13.5) as exllamav3 1.7.4, built from source:
    CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES="" TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 nice -n 19 \
      pip install --no-build-isolation --no-deps .
  Extension exllamav3_ext.cpython-313-x86_64-linux-gnu.so: 192 MB, sm_89 only (-gencode=arch=compute_89,code=sm_89). Log: /data/workspace/exl3-build.log
  Torch reuse: python3 -m venv --system-site-packages sees only /usr/lib packages, not /opt/venv, so the venv has
  site-packages/zz_opt_venv.pth pointing at /opt/venv/lib/python3.13/site-packages (torch 2.14.0+cu130, triton 3.8.0, etc.).
  Constraint file /data/workspace/exl3-constraints.txt pins torch==2.14.0 so pip never replaces it.
  Qwen4 support: exllamav3/architecture/qwen4_exp.py + qwen4_exp_mtp.py (Qwen4MoeForConditionalGeneration, MTP component).
- TabbyAPI (OpenAI /v1/chat/completions server for exllamav3): /data/workspace/tabbyAPI, theroyallab/tabbyAPI
  commit 9c601088440e225979cc217473a767878beb024b (2026-12-13). Its Python deps installed into the same venv
  (its pinned exllamav3 wheels are for torch 2.9/2.11, so they were NOT used; the source build above is).
  Config: /data/workspace/tabbyAPI/config.yml (copy: /data/home/competitors/tabby-config.yml)
  Model id: TabbyAPI names the model after its folder, so /data/models/tabby/qwen4 -> /data/models/exl3-4.17 (symlink).
- Model: /data/models/exl3-4.17 (HF turboderp/Qwen4-35B-A3B-exl3, branch 4.17bpw_h5_ng8 @ daa9b5fc34816312ed38e4e3602c59fc47a597d7)
    PRESENT: ngram_embedding.safetensors 20,800,491,544 B; mtp4.safetensors 471,453,567 B; config/tokenizer/quantization_config etc. (~85 MB)
    MISSING (disk floor): model-00001-of-00003.safetensors 8,261,653,898 B
                          model-00002-of-00003.safetensors 8,296,307,522 B
                          model-00003-of-00003.safetensors 3,186,181,240 B   (19.74 GB total)
  /data had 51 GB free after everything else; adding 19.74 GB would leave ~31 GB, under the 40 GB floor. To finish when space allows:
    cd /tmp && /opt/venv/bin/python -I -c 'from huggingface_hub import snapshot_download; snapshot_download("turboderp/Qwen4-35B-A3B-exl3", revision="4.17bpw_h5_ng8", local_dir="/data/models/exl3-4.17")'

### Launch (OpenAI-compatible, port 30000, model id qwen4) -- DO NOT RUN until the GPU is free and the shards are present

    cd /data/workspace/tabbyAPI && /data/workspace/exl3-venv/bin/python main.py

config.yml sets: port 30000, host 127.0.0.1, no auth, model_dir /data/models/tabby, model_name qwen4, backend exllamav3,
max_seq_len 40960, cache_size 81920 (2 x 40960), max_batch_size 2, cache_mode "8,8" (8-bit K and V),
draft_mode mtp (the checkpoint's own MTP head, mtp4.safetensors), draft_cache_mode "8,8", ngram_ram false
(the 20.8 GB n-gram table streams from disk; 24 GB RAM is too little to hold it).
Flash attention: exllamav3 always uses its own paged flash-attention kernels; there is no switch and no flash_attn package is needed.
The model card gives no other flags beyond "requires ExLlamaV3 v1.7.0" (1.7.4 installed).
Sampling per the Qwen4 card is per request (thinking: temperature 1.0, top_p 0.95, top_k 20).
