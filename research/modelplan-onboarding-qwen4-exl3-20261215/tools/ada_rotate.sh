#!/usr/bin/env bash
# Finish matched baselines before replacing their verified HF cache entries.
set -euo pipefail
models=${1:?model root}
kit=${2:?directory containing ninfer-all-1215}
out=${3:?new output directory}
py=${PYTHON:-.venv/bin/python}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
mkdir "$out"
exec 7>/tmp/memra-gpu.lock
flock -w 43200 7
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
ni=$models/ninfer-4090/qwen4_35b_a3b_lowram.ninfer
for suite in math extended short-retrieval; do
    inputs=inputs
    if [[ $suite = math ]]; then inputs=math1024; fi
    "$py" scripts/ada_campaign.py ninfer "$ni" "$out/ni" --bin other/ninfer_ids \
        --tokenizer "$models/drinkme-q4-24gb/tokenizer.json" --inputs "$inputs" --suite "$suite" --depths 0
done
gg=$models/gguf-nvfp4
llama=${LLAMA_BIN:?llama-server binary}
for d in 0 1; do
    opts=()
    if [[ $d == 1 ]]; then
        opts=(-md "$gg/mtp-Qwen4-35B-A3B-NVFP4-Q4K.gguf" --spec-type draft-mtp -ngld all
            -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 64)
    fi
    "$llama" -m "$gg/Qwen4-35B-A3B-NVFP4-Q6K.gguf" \
        --ple "$gg/Qwen4-35B-A3B-ngram-table-Q8_0.gguf" -ngl 999 -fa on -c 16384 \
        -np 1 -kvu -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU --jinja -ub 256 \
        --cache-ram 0 --alias qwen4 --host 127.0.0.1 --port 19052 "${opts[@]}" >"$out/llama-$d.log" 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true; wait "$server" || true' EXIT
    base=http://127.0.0.1:19052
    curl -fsS --retry 60 --retry-delay 2 --retry-connrefused --retry-max-time 125 \
        "$base/health" >"$out/llama-$d-health.json"
    "$py" scripts/ada_bench.py "$out/llama-$d.jsonl" --http ids --base "$base" --inputs warmed --tasks speed
    if [[ $d == 0 ]]; then
        "$py" scripts/ada_bench.py "$out/llama-math.jsonl" --http ids --base "$base" --inputs math1024 --tasks math
    fi
    kill "$server"
    wait "$server" || true
    trap - EXIT
done
"$py" scripts/ada_compare.py runs/ni-warm/speed-k0.decoded.jsonl "$out"/llama-[01].jsonl |tee "$out/llama.tsv"
flock -u 7
"$py" scripts/ada_storage.py "$models" evict gguf-nvfp4 ninfer-4090 |tee "$out/restore.txt"
export HF_XET_CACHE=${HF_XET_CACHE:-/var/tmp/q4-xet}
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_XET_SHARD_CACHE_SIZE_LIMIT=134217728
"$py" scripts/ada_storage.py "$models" fetch dflash2 wavecut wavecut-table |tee "$out/wavecut.txt"
export PYTHONPATH=$kit/ninfer-all-1215
"$py" -m scripts.pods.attach_dflash2 --base "$models/wavecut/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer" \
    --safetensors "$models/dflash2/model.safetensors" --config "$models/dflash2/config.json" \
    --output "$models/wavecut/dflash2.ninfer" --source base=4236d97bc7632ebd85dc76e5044935fcd1b73cf3 \
    --source draft=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 |tee "$out/attachment.json"
sha256sum "$models/wavecut/dflash2.ninfer" >"$out/attached.sha256"
