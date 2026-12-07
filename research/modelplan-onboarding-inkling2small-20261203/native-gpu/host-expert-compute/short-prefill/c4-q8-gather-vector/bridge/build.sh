#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$1
out=${here%/bridge}
source_dir=$work/crates/memra-engine/src/inkling2_gpu
test "$(git -C "$work" rev-parse HEAD)" = "$(cat "$out/native.commit")"
export MEMRA_WAVE_COPY=$source_dir/wave_gather_copy.rs MEMRA_WAVE_POOL=$source_dir/wave_gather_pool.rs
export CUDA_VISIBLE_DEVICES='' CARGO_TARGET_DIR=$out/bridge-target
cd "$here"
cargo build --locked --offline --release > "$out/bridge-build.log" 2>&1
install -m 0755 "$CARGO_TARGET_DIR/release/libinkling_c4_gather_profile.so" "$out/gather-vector.so"
objdump -d -C -Mintel "$out/gather-vector.so" | awk '/^[[:xdigit:]]+ <.*stream_copy.*>:/ {show=1} show {print} /^$/ {show=0}' > "$out/copy-kernels.asm"
rg -q 'vmovnt[^ ]*.*zmm' "$out/copy-kernels.asm"
rg -q 'vmovnt[^ ]*.*ymm' "$out/copy-kernels.asm"
cd "$out"
sha256sum bridge/lib.rs gather-vector.so copy-kernels.asm > bridge-sha256.txt
