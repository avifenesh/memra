#!/usr/bin/env bash
# Build the two existing production selector paths without linking the whole engine.
set -euo pipefail
src=$(dirname "$0")
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
python3 - "$1" "$build/topk_pair.cuh" <<'PY'
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
start = text.index('extern "C" __global__ void topk_rows_shard_f32(')
Path(sys.argv[2]).write_text(text[start:text.index("// Lo-clipped twin of sdpa_naive_w_f32", start)])
PY
nvcc -std=c++17 -O3 -arch="sm_$2" -I"$build" "$src/ada_topk_probe.cu" -o "$3"
