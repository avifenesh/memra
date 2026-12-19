#!/bin/bash
cd ~/q4
export MEMRA_Q4E_NGRAM_NVFP4=models/ngram-nvfp4.safetensors MEMRA_Q4E_NGRAM_NVFP4_OVER_EXL3=1 MEMRA_Q4E_EXL3_TRUNK=bf16 MEMRA_Q4E_TETHER_TRIM=trim64k.txt
B=memra/target/release/qwen4exp_ids; M=models/exl3-24gb
W=kvq,idxq=q8,trunkw8=0,graph=1,w8s,w8tether,projb16,w8smma,hc23mt,w8smmatether,shexpar,gdnw,tether4,idxr16
MEMRA_Q4E_SEAMS=$W $B $M 5 512 --tether models/tether < lsp_small.jsonl > out/lg2-t5.jsonl 2> out/lg2-t5.err; echo "spec rc=$?"
MEMRA_Q4E_SEAMS=$W $B $M 0 512 < lpl_big.jsonl > out/lg2-k0.jsonl 2> out/lg2-k0.err; echo "plain rc=$?"
python3 lsum.py out/lg2-t5.jsonl out/lg2-k0.jsonl
for f in out/lg2-t5.err out/lg2-k0.err; do tr -cd "[:print:]\n" < $f | grep -E "Error|error" | tail -1 | cut -c1-200; done
echo LONG2_DONE
