#!/bin/bash
cd ~/q4/memra && git fetch -q origin perf/q4-ada-x3dense-1218 && git checkout -q -f FETCH_HEAD && git apply ../lane29.patch && echo applied || exit 1
export PATH=/usr/local/cuda/bin:$PATH
( cargo build --release -p memra-engine --bin qwen4exp_ids ) > ../out/build-td.log 2>&1; echo "build rc=$?"; grep -E "^error" -A8 ../out/build-td.log | head -30
cd ~/q4
export MEMRA_Q4E_NGRAM_NVFP4=models/ngram-nvfp4.safetensors MEMRA_Q4E_NGRAM_NVFP4_OVER_EXL3=1 MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_TETHER_TRIM=trim64k.txt MEMRA_Q4E_W8S_DIET=1
B=memra/target/release/qwen4exp_ids; M=models/exl3-24gb
W=kvq,idxq=q8,trunkw8=0,graph=1,w8s,w8tether,projb16,w8smma,hc23mt,w8smmatether,shexpar,gdnw,tether4,idxr16
MEMRA_Q4E_SEAMS=$W $B $M 5 512 --tether models/tether < best24.jsonl > out/td-t5.jsonl 2> /dev/null; echo "short rc=$?"
python3 idsum.py out/td-t5.jsonl out/dt-d1-t5.jsonl
MEMRA_Q4E_SEAMS=$W $B $M 5 512 --tether models/tether < lt_spec.jsonl > out/lt-t5.jsonl 2> out/lt-t5.err; echo "long rc=$?"
python3 lsum.py out/lt-t5.jsonl
tr -cd "[:print:]\n" < out/lt-t5.err | grep -E "Error|error" | tail -1 | cut -c1-200
echo LT2_DONE
