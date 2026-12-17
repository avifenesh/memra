set -u
S=$HOME/memra-q4-ckpt-1217
SRC=$HOME/qwen-style-1216/q4-real
B=$S/bundle-band
M=$S/target/release/memra
R=$S/target/release/qwen4_moe_checkpoint_runner
cd $S/src
export PATH=$HOME/.cargo/bin:$PATH CARGO_TARGET_DIR=$S/target
cargo build --locked --release -p memra-cli --bin memra -p memra-reference --bin qwen4_moe_checkpoint_runner > $S/build10.log 2>&1; echo "build exit $?" >> $S/build10.log
rm -rf $B
date -u +%FT%TZ > $S/r10-started.txt
$M model verify checkpoint $SRC --against qwen4_moe --out $B > $S/step1c.log 2>&1; echo "exit $?" >> $S/step1c.log
/usr/bin/time -v $M model verify checkpoint $SRC --against qwen4_moe --out $B --oracle $S/hf-oracle.tsv --native-runner $R > $S/step3c.log 2>&1
echo "exit $?" >> $S/step3c.log
date -u +%FT%TZ > $S/r10-ended.txt
