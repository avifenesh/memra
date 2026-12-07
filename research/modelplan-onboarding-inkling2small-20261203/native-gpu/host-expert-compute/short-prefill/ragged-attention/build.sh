#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "${1:?Memra checkout}" && pwd)
out=${2:?output directory}
trial=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
cd "$repo"
git diff --exit-code 04c32a6829d5d5c0822015ef7de4bd4b96e42a91 -- crates/memra-engine/cu
export CUDA_VISIBLE_DEVICES=''
/usr/local/cuda-13.1/bin/nvcc -ccbin /usr/bin/g++-14 -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120a \
    -Xcompiler -fPIC --shared --cudart=shared -Xlinker -rpath -Xlinker /usr/local/cuda/lib64 \
    -Icrates/memra-engine/cu "$trial/operator.cu" -o "$out/attention.so.pending"
nm -D --defined-only "$out/attention.so.pending" | rg ' T memra_trial_ragged_q8$'
mv "$out/attention.so.pending" "$out/attention.so"
