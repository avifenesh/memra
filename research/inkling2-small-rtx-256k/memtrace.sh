#!/bin/bash
# start server only, sample memory, kill on low memory
cd /data/workspace/bench
export MEMRA_INKLING_FULL_KV=q8 MEMRA_INKLING_WINDOW_KV=q8 MEMRA_INKLING_EXL3_HOST_RANKS=0 MEMRA_INKLING_EXL3_HOST_SINGLE_DECODE_RANKS=0 MEMRA_INKLING_ON_DEMAND_FULL_KV=1
export MEMRA_INKLING_EXL3_SHARE_EXPERT_MIX_TAIL=1 MEMRA_INKLING_EXL3_EXPERT_PAIR_TILE=1024 MEMRA_INKLING_EXL3_REUSE_STAGED_PREFILL=1 MEMRA_INKLING_COMPACT_WINDOW_KV=1
export MEMRA_INKLING_PACKED_WINDOW_TILE=128 MEMRA_INKLING_PACKED_SCORE_ROWS=1 MEMRA_INKLING_EXL3_DECODE_TRANSITION_HINTS=/data/workspace/bench/decode-transition-hints.json
export MEMRA_INKLING_HOST_RAM_CACHE_GIB=0 MEMRA_INKLING_LAYER_GRAPHS=1 MEMRA_INKLING_EXL3_CONTIGUOUS_UPLOADS=1
export MEMRA_INKLING_EXL3_MMA=1 MEMRA_INKLING_FA_PREFILL=1 MEMRA_INKLING_PIN_HOST_GIB=${PIN:-88} MEMRA_INKLING_PIN_PRIORITY_FILE=/data/workspace/bench/prio_s70.json
export MEMRA_INKLING_EXL3_LAYER_CACHE_FILE=/data/workspace/bench/policy_s70.json
( sleep 1000 | /data/workspace/serving/inkling2-dev.native --model /data/models/mel-3.17bpw 266240 8192 70000 2 2>&1 | while read l; do echo "$(date +%T) SRV $l" | cut -c1-300; done ) &
for i in $(seq 1 300); do
  P=$(pgrep -f "dev[.]native --model" | head -1)
  a=$(awk '/AnonPages/{print int($2/1048576)}' /proc/meminfo); s=$(awk '/Shmem:/{print int($2/1048576)}' /proc/meminfo)
  r=$( [ -n "$P" ] && awk '/RssAnon|RssFile|RssShmem|VmLck|VmPin/{printf "%s=%d ",$1,$2/1048576}' /proc/$P/status )
  echo "$(date +%T) anon=$a shm=$s $r gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
  if grep -q '"event":"ready"' /proc/self/fd/1 2>/dev/null; then :; fi
  sleep 2
done
pkill -f "dev[.]native --model"; pkill -f "sleep 1000"
