#!/usr/bin/env bash
set -euo pipefail

checkout=$1
output=$2
target=$3
cd "$checkout"
test "$(git rev-parse HEAD^)" = e08bc4e7b86e1ecb4cc9b6e82656589e3090a3b6
test "$(git rev-parse HEAD)" = "$(cat "$output/native.commit")"
test -z "$(git status --porcelain --untracked-files=no)"
export CUDA_VISIBLE_DEVICES=""
export CUDA_HOME=/usr/local/cuda-13.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$HOME/.cargo/bin:$PATH"
export MEMRA_CUDA_ARCH=120a CARGO_BUILD_JOBS=3
export CARGO_TARGET_DIR="$target"

cargo build --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$output/build.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --lib inkling2_gpu > "$output/engine-tests.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$output/protocol-tests.log" 2>&1
for log in engine-tests protocol-tests; do
    rg -q 'test result: ok\. [1-9][0-9]* passed; 0 failed' "$output/$log.log"
done
install -m 0755 "$target/release/inkling2-exl3" "$output/visit-retention.pending"
mv "$output/visit-retention.pending" "$output/visit-retention.native"
cd "$output"
sha256sum visit-retention.native native.patch engine-tests.log protocol-tests.log > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
