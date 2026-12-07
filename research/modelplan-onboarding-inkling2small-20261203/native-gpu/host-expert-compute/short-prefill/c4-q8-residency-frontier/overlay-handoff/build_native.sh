#!/bin/bash
set -euo pipefail
work=$1
out=$2
cd "$work"
test "$(git rev-parse HEAD)" = "$(cat "$out/native.commit")"
test "$(git rev-parse HEAD^)" = 5b2bf03e65f136cbbe2658dee595cf419ff0b8f0
git diff HEAD^ HEAD | cmp - "$out/native.patch"
export CUDA_VISIBLE_DEVICES='' CUDA_HOME=/usr/local/cuda-13.1
export CUDA_PATH="$CUDA_HOME" PATH="$CUDA_HOME/bin:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$3" CARGO_BUILD_JOBS=3 MEMRA_CUDA_ARCH=120a
cargo build --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$out/build.log" 2>&1
cargo test --locked --release -p memra-gguf --lib safetensors > "$out/mapping-tests.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --lib inkling2_gpu > "$out/engine-tests.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$out/protocol-tests.log" 2>&1
for log in mapping-tests engine-tests protocol-tests; do rg -q 'test result: ok\. [1-9][0-9]* passed; 0 failed' "$out/$log.log"; done
install -m 0755 "$CARGO_TARGET_DIR/release/inkling2-exl3" "$out/visit-retention.pending"
mv "$out/visit-retention.pending" "$out/visit-retention.native"
cd "$out"
sha256sum native.patch visit-retention.native build.log engine-tests.log protocol-tests.log > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
