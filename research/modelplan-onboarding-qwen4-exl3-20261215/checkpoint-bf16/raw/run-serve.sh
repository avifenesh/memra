set -u
S=$HOME/memra-q4-ckpt-1217
SRC=$HOME/qwen-style-1216/q4-real
B=$S/bundle-band
cd $S/src
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH CARGO_TARGET_DIR=$S/target-gpu MEMRA_CUDA_ARCH=121a
cargo build --locked --release -p memra-server --bin memra-server > $S/build-server2.log 2>&1; echo "exit $?" >> $S/build-server2.log
date -u +%FT%TZ > $S/r12-started.txt
rm -f $B/serve.log $B/serve-gate.tsv $B/serve-response.json
MEMRA_SERVE_VERIFY_TIMEOUT_S=1800 /usr/bin/time -v $S/target/release/memra model verify serve $SRC --against qwen4_moe --out $B --native-runner $S/target-gpu/release/memra-server > $S/serve2.log 2>&1
echo "exit $?" >> $S/serve2.log
date -u +%FT%TZ > $S/r12-ended.txt
