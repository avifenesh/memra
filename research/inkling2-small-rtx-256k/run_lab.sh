#!/bin/bash
cd /data/workspace/bench
export MEMRA_INKLING_ZERO_COPY_DECODE=${ZC:-0} MEMRA_INKLING_EXL3_MMA=1 MEMRA_INKLING_FA_PREFILL=1 MEMRA_INKLING_FD_DECODE=1 MEMRA_INKLING_PIN_HOST_GIB=${PIN:-113} MEMRA_INKLING_HOST_RAM_CACHE_GIB=0
export MEMRA_INKLING_PIN_PRIORITY_FILE=/data/workspace/bench/${PRIO:-prio_d32.json} MEMRA_INKLING_EXL3_LAYER_CACHE_FILE=/data/workspace/bench/${POLICY:-policy_d32.json}
python3 -u decode_lab.py --mib 70000 > ${LOG:-lab.log} 2>&1
