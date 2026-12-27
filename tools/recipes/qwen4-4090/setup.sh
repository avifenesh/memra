#!/bin/bash
# Qwen4-35B-A3B on one RTX 4090: download the pinned artifacts, build memra-server at the tested
# commit and start it on 127.0.0.1:19453. Usage: bash setup.sh [DIR]  (default ~/qwen4-4090)
# Needs: RTX 4090 (24 GB), NVIDIA driver with CUDA 13, CUDA 13 toolkit (nvcc), rustup, git,
# python3, the Hugging Face CLI (hf), about 70 GB of disk and 24 GB of host RAM.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)   # the recipe folder, resolved before any cd
DIR=${1:-$HOME/qwen4-4090}
COMMIT=96c6e0042e337525bf8fc24c62f258b5c8d1b064   # main: engine as tested on the 4090 at 6bb765f197, plus the sampled-draft fix
mkdir -p "$DIR/models" "$DIR/logs"
cd "$DIR"
command -v hf >/dev/null || { echo "install the Hugging Face CLI: pip install -U 'huggingface_hub[cli]'"; exit 1; }
command -v nvcc >/dev/null || export PATH=/usr/local/cuda/bin:$PATH
command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA 13 toolkit"; exit 1; }
command -v cargo >/dev/null || { echo "cargo not found: install rustup"; exit 1; }

echo "[1/3] downloading model, drafter, n-gram table and vision tower shards (about 61 GB)"
# Downloads run in the background; each one's exit status is checked before the files are used.
DL_NAMES=() DL_PIDS=()
dl() { local name=$1; shift; hf download "$@" > "logs/dl-$name.log" 2>&1 & DL_NAMES+=("$name") DL_PIDS+=($!); }
dl target Avifenesh/Qwen4-35B-A3B-EXL3-24GB --revision 0f66aed15f29b6cba390ec5a219482f2245baba8 \
  --local-dir models/exl3-24gb
dl dflash2 Avifenesh/Qwen4-35B-A3B-Dflash2-agentic --revision 79e595c57df3ceaddefd88f5018e2ccdbf11bdd0 \
  --local-dir models/dflash2
dl ngram Avifenesh/Qwen4-35B-A3B-4090-lane ngram/ngram-nvfp4.safetensors \
  --local-dir models/lane
# The EXL3 export quantizes the vision tower; the BF16 tower comes from Qwen's FP8 checkpoint
# (only the 4 shards that hold model.visual.*).
dl vision Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
  model.safetensors.index.json model-00011-of-00033.safetensors model-00031-of-00033.safetensors \
  model-00032-of-00033.safetensors model-00033-of-00033.safetensors \
  --local-dir models/fp8-vision-src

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
failed=0
for i in "${!DL_PIDS[@]}"; do
  wait "${DL_PIDS[$i]}" || { echo "download ${DL_NAMES[$i]} failed; see logs/dl-${DL_NAMES[$i]}.log"; tail -5 "logs/dl-${DL_NAMES[$i]}.log"; failed=1; }
done
[ "$failed" = 0 ] || { echo "rerun setup.sh to resume the downloads"; exit 1; }
for f in models/exl3-24gb/config.json models/dflash2/config.json models/lane/ngram/ngram-nvfp4.safetensors \
  models/fp8-vision-src/model-00011-of-00033.safetensors models/fp8-vision-src/model-00033-of-00033.safetensors; do
  [ -s "$f" ] || { echo "missing after download: $f"; exit 1; }
done
ln -sf lane/ngram/ngram-nvfp4.safetensors models/ngram-nvfp4.safetensors
# The server finds the tower in the model's sibling folder and loads it only for image requests.
python3 "$HERE/extract_vision.py" models/fp8-vision-src models/exl3-24gb-vision/outside.safetensors
rm -rf models/fp8-vision-src

echo "[3/3] starting the server"
cp "$HERE/serve.sh" "$HERE/qwen4-meta.toml" .
bash serve.sh
