#!/usr/bin/env bash
set -eu
src=$(dirname "$0")
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
python3 - "$1" "$build/hc.cuh" <<'PY'
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
start = text.index("// Row-count template (T == t):")
end = text.index("// ---- qwen4_exp fused gate+up+silu sel matvec", start)
Path(sys.argv[2]).write_text(text[start:end])
PY
nvcc -std=c++17 -O3 -arch="sm_$2" -I"$build" "$src/ada_hc_probe.cu" -o "$3"
