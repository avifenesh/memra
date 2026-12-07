#!/bin/bash
set -euo pipefail
work=$1
out=$2
target=$3
cd "$work"
test "$(git rev-parse HEAD)" = "$(cat "$out/native.commit")"
test "$(git rev-parse HEAD^)" = b1b683bf800c1942d07ba1716284b6159b9eb6fd
test -z "$(git status --porcelain --untracked-files=no)"
git diff HEAD^ HEAD | cmp - "$out/native.patch"
export CUDA_VISIBLE_DEVICES=""
export CUDA_HOME=/usr/local/cuda-13.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$target" CARGO_BUILD_JOBS=3 MEMRA_CUDA_ARCH=120a
cargo build --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$out/build.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --lib inkling2_gpu > "$out/engine-tests.log" 2>&1
cargo test --locked --release -p memra-engine --features inkling-host-experts --bin inkling2-exl3 > "$out/protocol-tests.log" 2>&1
rg -q 'scattered_host_spans_preserve_all_expert_fields_and_bits ... ok' "$out/engine-tests.log"
rg -q 'solo_route_capture_requires_one_decode_grant ... ok' "$out/protocol-tests.log"
for suite in engine protocol; do
    rg -q 'test result: ok\. [1-9][0-9]* passed; 0 failed' "$out/$suite-tests.log"
done
install -m 0755 "$target/release/inkling2-exl3" "$out/visit-retention.pending"
mv "$out/visit-retention.pending" "$out/visit-retention.native"
cd "$out"
sha256sum visit-retention.native native.patch engine-tests.log protocol-tests.log build.log > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
