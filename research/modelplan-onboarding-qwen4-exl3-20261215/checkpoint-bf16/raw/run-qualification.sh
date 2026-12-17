set -u
S=$HOME/memra-q4-ckpt-1217
R=$S/qual-src
SRC=$HOME/qwen-style-1216/q4-real
LEASE=$(~/.local/bin/sparklock status --unit cb33 | head -1 | sed -n 's/.* id \(.*\)$/\1/p')
cd $R
git fetch -q --depth 1 origin integrate/qwen4-exl3-1216 && git checkout -q FETCH_HEAD && git rev-parse HEAD > $S/qual2-rev.txt
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH CARGO_TARGET_DIR=$R/target MEMRA_CUDA_ARCH=121a CARGO_BUILD_JOBS=12
cargo build --locked --release -p memra-server --bin memra-server -p memra-cli --bin memra > $S/qual2-build.log 2>&1; echo "exit $?" >> $S/qual2-build.log
date -u +%FT%TZ > $S/qual2-started.txt
PATH=$HOME/.local/bin:$PATH python3 tools/collect-serving-qualification.py --family qwen4_moe --lease "cb33:$LEASE" \
  --model $SRC --server $R/target/release/memra-server --cli $R/target/release/memra \
  --inspection $S/bundle-band --out $S/qualification-$(cut -c1-7 $S/qual2-rev.txt) --port 18431 > $S/qual2.log 2>&1
echo "exit $?" >> $S/qual2.log
date -u +%FT%TZ > $S/qual2-ended.txt
