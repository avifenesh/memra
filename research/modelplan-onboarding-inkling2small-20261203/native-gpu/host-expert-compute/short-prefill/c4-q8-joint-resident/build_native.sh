#!/bin/bash
set -euo pipefail
work=$1
out=$2
target=$3
cd "$work"
test "$(git rev-parse HEAD)" = "$(cat "$out/native.commit")"
test "$(git rev-parse HEAD^)" = 5b2bf03e65f136cbbe2658dee595cf419ff0b8f0
test -z "$(git status --porcelain --untracked-files=no)"
git diff HEAD^ HEAD | cmp - "$out/native.patch"
export CUDA_VISIBLE_DEVICES=""
export CUDA_HOME=/usr/local/cuda-13.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$target" CARGO_BUILD_JOBS=3 MEMRA_CUDA_ARCH=120a
# Keep compilation traffic out of the ordinary-RAM timings on this same host.
while systemctl --user is-active --quiet memra-inkling-retained-pack-scatter; do
    sleep 15
done
cargo build --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$out/build.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --lib inkling2_gpu > "$out/engine-tests.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$out/protocol-tests.log" 2>&1
rg -q 'grouped_resident_first_preserves_pageable_split_and_grouped_banked_fills ... ok' "$out/engine-tests.log"
for suite in engine protocol; do
    rg -q 'test result: ok\. [1-9][0-9]* passed; 0 failed' "$out/$suite-tests.log"
done
install -m 0755 "$target/release/inkling2-exl3" "$out/visit-retention.pending"
mv "$out/visit-retention.pending" "$out/visit-retention.native"
cd "$out"
sha256sum visit-retention.native native.patch engine-tests.log protocol-tests.log build.log > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
