#!/bin/bash
# Qwen4-35B-A3B on one RTX 4090: download the pinned artifacts, build memra-server at the tested
# commit and start it on 127.0.0.1:19453. Usage: bash setup.sh [DIR]  (default ~/qwen4-4090)
# Needs: RTX 4090 (24 GB), NVIDIA driver with CUDA 13, CUDA 13 toolkit (nvcc), rustup, git,
# the Hugging Face CLI (hf), about 60 GB of disk and 24 GB of host RAM.
set -euo pipefail
DIR=${1:-$HOME/qwen4-4090}
COMMIT=e963ef6e805e2780def3dbab405498539494a1cc   # tested serving commit (branch perf/q4-ada-x3dense-1218)
mkdir -p "$DIR/models" "$DIR/logs"
cd "$DIR"
command -v hf >/dev/null || { echo "install the Hugging Face CLI: pip install -U 'huggingface_hub[cli]'"; exit 1; }
command -v nvcc >/dev/null || export PATH=/usr/local/cuda/bin:$PATH
command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA 13 toolkit"; exit 1; }
command -v cargo >/dev/null || { echo "cargo not found: install rustup"; exit 1; }

echo "[1/3] downloading model, drafter and n-gram table (about 51 GB)"
hf download Avifenesh/Qwen4-35B-A3B-EXL3-24GB --revision 0f66aed15f29b6cba390ec5a219482f2245baba8 \
  --local-dir models/exl3-24gb > logs/dl-target.log 2>&1 &
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
  --local-dir models/dflash2 > logs/dl-dflash2.log 2>&1 &
hf download Avifenesh/Qwen4-35B-A3B-4090-lane ngram/ngram-nvfp4.safetensors \
  --local-dir models/lane > logs/dl-ngram.log 2>&1 &

echo "[2/3] building memra-server at ${COMMIT:0:10} (10 to 20 minutes)"
if [ ! -d memra ]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/avifenesh/memra memra
  git -C memra sparse-checkout init --cone
  git -C memra sparse-checkout set crates tools docs research/q4-ada-280-1218
fi
git -C memra fetch -q origin "$COMMIT"
git -C memra checkout -q -f "$COMMIT"
(cd memra && cargo build --release -p memra-server) > logs/build.log 2>&1 || { tail -30 logs/build.log; exit 1; }
cp memra/research/q4-ada-280-1218/tether-trim-64k.txt trim64k.txt
wait
ln -sf lane/ngram/ngram-nvfp4.safetensors models/ngram-nvfp4.safetensors

echo "[3/3] starting the server"
cp "$(dirname "$0")/serve.sh" "$(dirname "$0")/qwen4-meta.toml" . 2>/dev/null || \
  cp memra/tools/recipes/qwen4-4090/serve.sh memra/tools/recipes/qwen4-4090/qwen4-meta.toml .
bash serve.sh
