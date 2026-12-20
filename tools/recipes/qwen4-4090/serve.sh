#!/bin/bash
# Start memra-server for Qwen4-35B-A3B on an RTX 4090 from the directory setup.sh prepared.
# 262,144-token context, 8-bit KV, DFlash2 drafter, n-gram table in host memory.
# Optional: MEMRA_API_KEY=... to require a key; ADDR=0.0.0.0:19453 to listen beyond localhost.
set -euo pipefail
cd "${1:-$(dirname "$0")}"
pkill -x memra-server 2>/dev/null && sleep 3 || true
export MEMRA_MODELS="qwen4=$PWD/models/exl3-24gb" MEMRA_ADDR=${ADDR:-127.0.0.1:19453} MEMRA_CTX=262144 \
  MEMRA_Q4E_SESSIONS=1 MEMRA_Q4E_PREFILL_CHUNK=1024 \
  MEMRA_Q4E_DFLASH2=$PWD/models/dflash2 MEMRA_Q4E_D2_TRIM=$PWD/trim64k.txt \
  MEMRA_MODEL_METADATA=$PWD/qwen4-meta.toml \
  MEMRA_STREAM_TTFT_MS_MAX=900000 MEMRA_SSE_PREFILL_COMMIT_MS=60000 \
  MEMRA_Q4E_NGRAM_NVFP4=$PWD/models/ngram-nvfp4.safetensors MEMRA_Q4E_NGRAM_NVFP4_OVER_EXL3=1 \
  MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_W8S_DIET=1 MEMRA_Q4E_IDX_SCORE_CAP_MF=8 MEMRA_Q4E_FA_Q8=1 \
  MEMRA_Q4E_IDX_ROWS=1 MEMRA_Q4E_IDX_TOPK_MC=1 \
  MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=1,w8s,w8tether,projb16,w8smma,hc23mt,w8smmatether,shexpar,gdnw,tether4,idxr16
nohup "${CARGO_TARGET_DIR:-memra/target}/release/memra-server" > logs/server.log 2>&1 < /dev/null &
for i in $(seq 1 100); do
  curl -sf "http://${MEMRA_ADDR}/readyz" > /dev/null && { echo "ready on http://${MEMRA_ADDR} after $((i * 3)) s"; exit 0; }
  sleep 3
done
echo "not ready; see logs/server.log"; tail -20 logs/server.log; exit 1
