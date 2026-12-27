#!/bin/bash
# serve_arm.sh BIN DRAFTER CUTOFF PORT LOG [TRACE]: start one memra-server arm and wait until ready.
# DRAFTER: agentic | radixark | tether | none. Prints the pid.
set -u
R=$HOME/.cache/memra-exact-spec; BIN=$1 D=$2 C=$3 PORT=$4 LOG=$5 TRACE=${6:-}
export MEMRA_COMPAT=openai MEMRA_ADDR=127.0.0.1:$PORT MEMRA_MODELS="qwen4=$R/models/exl3-24gb" MEMRA_CTX=${CTX:-24576} \
  MEMRA_Q4E_SESSIONS=1 MEMRA_Q4E_PREFILL_CHUNK=1024 MEMRA_MODEL_METADATA=$R/qwen4-meta.toml \
  MEMRA_Q4E_NGRAM_NVFP4=$R/models/lane/ngram/ngram-nvfp4.safetensors MEMRA_Q4E_NGRAM_NVFP4_OVER_EXL3=1 \
  MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_W8S_DIET=1 MEMRA_Q4E_IDX_SCORE_CAP_MF=8 MEMRA_Q4E_FA_Q8=1 \
  MEMRA_Q4E_IDX_ROWS=1 MEMRA_Q4E_IDX_TOPK_MC=1 \
  MEMRA_Q4E_SEAMS=kvq,idxq=q8,trunkw8=0,graph=1,w8s,w8tether,projb16,w8smma,hc23mt,w8smmatether,shexpar,gdnw,tether4,idxr16
case $D in
  agentic|radixark) export MEMRA_Q4E_DFLASH2=$R/models/dflash2-$D MEMRA_Q4E_D2_CUTOFF=$C MEMRA_Q4E_D2_TRIM=$R/trim64k.txt;;
  tether) export MEMRA_Q4E_TETHER=$R/models/tether MEMRA_Q4E_TETHER_DEPTH=5 MEMRA_Q4E_TETHER_CUTOFF=$C;;
esac
[ -n "$TRACE" ] && export MEMRA_Q4E_SPEC_TRACE=$TRACE MEMRA_ENV_AUDIT=warn
nohup "$BIN" > "$LOG" 2>&1 < /dev/null &
pid=$!
for _ in $(seq 1 90); do
  kill -0 $pid 2>/dev/null || { echo "server died" >&2; tail -20 "$LOG" >&2; exit 1; }
  curl -sf "http://$MEMRA_ADDR/readyz" > /dev/null && { echo $pid; exit 0; }
  sleep 2
done
echo "not ready" >&2; kill $pid; exit 1
