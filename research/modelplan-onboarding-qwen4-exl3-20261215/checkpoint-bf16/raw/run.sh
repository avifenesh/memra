set -u
S=$HOME/memra-q4-ckpt-1217
SRC=$HOME/qwen-style-1216/q4-real
B=$S/bundle-real
M=$S/target/release/memra
R=$S/target/release/qwen4_moe_checkpoint_runner
cd $S/src
date -u +%FT%TZ > $S/r5-started.txt
rm -f $S/hf-oracle.tsv $S/hf-oracle.json
PYTHONPATH=$HOME/qwen-style-1216/hf527 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= /usr/bin/time -v $HOME/qwen4-train-env/bin/python -u $S/capture_oracle_bf16table.py --model $SRC --out $S/hf-oracle.tsv --receipt $S/hf-oracle.json > $S/oracle2.log 2>&1
echo "exit $?" >> $S/oracle2.log
date -u +%FT%TZ > $S/r5-oracle-ended.txt
$M model verify checkpoint $SRC --against qwen4_moe --out $B > $S/step1b.log 2>&1; echo "exit $?" >> $S/step1b.log
/usr/bin/time -v $M model verify checkpoint $SRC --against qwen4_moe --out $B --oracle $S/hf-oracle.tsv --native-runner $R > $S/step3b.log 2>&1
echo "exit $?" >> $S/step3b.log
date -u +%FT%TZ > $S/r5-ended.txt
