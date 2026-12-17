set -u
S=$HOME/memra-q4-ckpt-1217
R=$S/qual-src
SRC=$HOME/qwen-style-1216/q4-real
B=$S/bundle-route
cd $R
git fetch -q --depth 1 origin integrate/qwen4-exl3-1216 && git checkout -q FETCH_HEAD && git rev-parse HEAD > $S/r14-rev.txt
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH CARGO_TARGET_DIR=$R/target MEMRA_CUDA_ARCH=121a CARGO_BUILD_JOBS=12
cargo build --locked --release -p memra-server --bin memra-server --bin qwen4-moe-route-checkpoint -p memra-cli --bin memra > $S/r14-build.log 2>&1; echo "exit $?" >> $S/r14-build.log
rm -rf $B && cp -a $S/bundle-band $B && rm -f $B/serve* $B/native-oracle.tsv $B/checkpoint-parity.tsv
date -u +%FT%TZ > $S/r14-started.txt
export MEMRA_Q4E_SEAMS=kvq=0,trunkw8=0,idxq=f32,pfgroup=0,pfmoe=0,pfgemm=0,pffa=0
/usr/bin/time -v $R/target/release/memra model verify checkpoint $SRC --against qwen4_moe --out $B --oracle $S/hf-oracle.tsv --native-runner $R/target/release/qwen4-moe-route-checkpoint > $S/route-ckpt.log 2>&1
echo "exit $?" >> $S/route-ckpt.log
date -u +%FT%TZ > $S/r14-ended.txt
