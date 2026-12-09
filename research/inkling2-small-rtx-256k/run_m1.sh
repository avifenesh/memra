#!/bin/bash
cd /data/workspace/bench
MEMRA_INKLING_EXL3_MMA=1 MEMRA_INKLING_FA_PREFILL=1 MEMRA_INKLING_FD_DECODE=1 MEMRA_INKLING_PIN_HOST_GIB=${PIN:-96} MEMRA_INKLING_HOST_RAM_CACHE_GIB=0 MAX_ANON_GIB=118 \
MEMRA_INKLING_PIN_PRIORITY_FILE=/data/workspace/bench/${PRIO:-prio_m70.json} MEMRA_INKLING_EXL3_LAYER_CACHE_FILE=/data/workspace/bench/${POLICY:-policy_m70.json} \
python3 -u lc_bench.py --sizes ${SIZES:-8192} --kinds ${KINDS:-prose} --sessions ${SESS:-1} --mix "${MIX:-}" --decode ${DEC:-96} --chunk ${CHUNK:-8184} --mib 70000 --out ${OUT:-lc_m1.jsonl} > ${LOG:-lc_m1.log} 2>&1
echo RUN_DONE >> ${LOG:-lc_m1.log}
