#!/usr/bin/env bash
set -euo pipefail
checkout=$1
output=$2
target=$3
mkdir -p "$output"
cd "$checkout"
test "$(git rev-parse HEAD)" = a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e
git diff HEAD --binary > "$output/source.patch"
test "$(sha256sum "$output/source.patch" | cut -d ' ' -f1)" = 32180333a103443024be17a990482ccd3511e27bd3219fcd6be120e51c62fdff
export CUDA_VISIBLE_DEVICES=""
export CUDA_HOME=/usr/local/cuda-13.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$HOME/.cargo/bin:$PATH"
export MEMRA_CUDA_ARCH=120a
export CARGO_TARGET_DIR="$target"
cargo build --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$output/build.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --lib inkling2_gpu > "$output/tests.log" 2>&1
grep -Eq 'test result: ok\. [1-9][0-9]* passed; 0 failed' "$output/tests.log"
install -m 0755 "$target/release/inkling2-exl3" "$output/inkling2-exl3.pending"
mv "$output/inkling2-exl3.pending" "$output/inkling2-exl3"
sha256sum "$output/inkling2-exl3" "$output/build.log" "$output/tests.log" > "$output/SHA256SUMS.pending"
mv "$output/SHA256SUMS.pending" "$output/SHA256SUMS"
