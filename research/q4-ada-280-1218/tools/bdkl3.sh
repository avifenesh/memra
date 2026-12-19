#!/bin/bash
cd ~/q4
export MEMRA_Q4E_NGRAM_NVFP4=models/ngram-nvfp4.safetensors MEMRA_Q4E_NGRAM_NVFP4_OVER_EXL3=1 MEMRA_Q4E_EXL3_TRUNK=bf16
B=memra/target/release/qwen4exp_ids; M=models/exl3-24gb
W=kvq,idxq=q8,trunkw8=0,graph=1,w8s,w8tether,projb16,w8smma,hc23mt,w8smmatether,shexpar,gdnw,tether4,idxr16
for D in 0 1; do for CH in 8 512; do
python3 - $D $CH <<'EOF'
import json, sys
d, ch = sys.argv[1], sys.argv[2]
with open(f'score-x{d}{ch}.jsonl','w') as f:
    for i,l in enumerate(open('score-dt0.jsonl')):
        if i > 1: break
        r=json.loads(l); r['ids']=r['ids'][:4112+64]; r['score']['out']=f'out/score/x{d}{ch}-{i}.f32'; f.write(json.dumps(r)+'\n')
EOF
MEMRA_Q4E_W8S_DIET=$D MEMRA_Q4E_SEAMS=$W $B $M 0 $CH < score-x$D$CH.jsonl > /dev/null 2> out/x.err; echo "d$D ch$CH rc=$?"
done; done
for D in 0 1; do
python3 -c "import json; print(json.dumps([[f'out/score/x${D}8-{i}.f32', f'out/score/x${D}512-{i}.f32', 248320] for i in range(2)]))" > pairs-x.json
echo "diet $D: chunk 8 vs 512"; uv run --no-project -q --with numpy python kl.py pairs-x.json
done
rm -f out/score/x*.f32
echo DKL3_DONE
