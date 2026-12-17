set -u
S=$HOME/memra-q4-ckpt-1217
SRC=$HOME/qwen-style-1216/q4-real
date -u +%FT%TZ > $S/r8-started.txt
PYTHONPATH=$HOME/qwen-style-1216/hf527 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 /usr/bin/time -v $HOME/qwen4-train-env/bin/python -u $S/capture_oracle_bf16table.py --device cuda-stream --model $SRC --out $S/hf-oracle-gpu.tsv --receipt $S/hf-oracle-gpu.json > $S/oracle-gpu-stream.log 2>&1
echo "exit $?" >> $S/oracle-gpu-stream.log
date -u +%FT%TZ > $S/r8-ended.txt
