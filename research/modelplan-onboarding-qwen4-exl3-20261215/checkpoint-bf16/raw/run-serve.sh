set -u
S=$HOME/memra-q4-ckpt-1217
R=$S/qual-src
SRC=$HOME/qwen-style-1216/q4-real
B=$S/bundle-serve-final
cd $R
git fetch -q --depth 1 origin integrate/qwen4-exl3-1216 && git checkout -q FETCH_HEAD && git rev-parse HEAD > $S/r13-rev.txt
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH CARGO_TARGET_DIR=$R/target MEMRA_CUDA_ARCH=121a CARGO_BUILD_JOBS=12
cargo build --locked --release -p memra-server --bin memra-server -p memra-cli --bin memra > $S/r13-build.log 2>&1; echo "exit $?" >> $S/r13-build.log
rm -rf $B && cp -a $S/bundle-band $B && rm -f $B/serve.log $B/serve-gate.tsv $B/serve-response.json
date -u +%FT%TZ > $S/r13-started.txt
MEMRA_SERVE_VERIFY_TIMEOUT_S=1800 /usr/bin/time -v $R/target/release/memra model verify serve $SRC --against qwen4_moe --out $B --native-runner $R/target/release/memra-server > $S/serve3.log 2>&1
echo "exit $?" >> $S/serve3.log
date -u +%FT%TZ > $S/r13-ended.txt
