#!/usr/bin/env bash
# Inputs are kernels.cu before and after the short-window change.
set -eu
src=$(dirname "$0")
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
python3 - "$1" "$2" "$build/dense_pair.cuh" <<'PY'
from pathlib import Path
import sys
before, after, out = map(Path, sys.argv[1:])
def body(path, first):
    text = path.read_text()
    start = text.index(first)
    return text[start:text.index("// bf16-weight twin of hc_inject_gates_f32", start)]
name = "qmatvec_bf16w_mt_f32"
old = body(before, 'extern "C" __global__ void '+name+'(')
assert "q4e_bf16_short" not in old
out.write_text(old.replace(name, "baseline") + body(after, "// Short verify windows:"))
PY
nvcc -std=c++17 -O3 -arch="sm_$3" -I"$build" "$src/ada_dense_probe.cu" -o "$4"
