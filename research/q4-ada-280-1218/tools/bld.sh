#!/bin/bash
cd ~/q4
export MEMRA_Q4E_NGRAM_NVFP4=models/ngram-nvfp4.safetensors MEMRA_Q4E_NGRAM_NVFP4_OVER_EXL3=1 MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_TETHER_TRIM=trim64k.txt MEMRA_Q4E_W8S_DIET=1
B=memra/target/release/qwen4exp_ids; M=models/exl3-24gb
W=kvq,idxq=q8,trunkw8=0,graph=1,w8s,w8tether,projb16,w8smma,hc23mt,w8smmatether,shexpar,gdnw,tether4,idxr16
MEMRA_Q4E_SEAMS=$W $B $M 5 512 --tether models/tether < ld_spec.jsonl > out/ld-t5.jsonl 2> out/ld-t5.err; echo "spec rc=$?"
MEMRA_Q4E_SEAMS=$W $B $M 0 512 < ld_plain.jsonl > out/ld-k0.jsonl 2> out/ld-k0.err; echo "plain rc=$?"
python3 lsum.py out/ld-t5.jsonl out/ld-k0.jsonl
for f in out/ld-t5.err out/ld-k0.err; do tr -cd "[:print:]\n" < $f | grep -E "Error|error" | tail -1 | cut -c1-200; done
echo LD_DONE
