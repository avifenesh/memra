#!/usr/bin/env bash
# Build against the configured Ninja tree, including its pinned media dependencies.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
root=$(realpath "${1:?NInfer-all checkout}")
out=$(realpath -m "${2:?destination}")
mkdir -p "$out"
cd "$root/build-89"
flags=(-std=c++20 -DNINFER_ALL -O3 -DNDEBUG -I../include -I../include/ninfer -I../src -I../third_party -Igenerated -I/usr/local/cuda/include)
for name in ids panel; do
    g++-13 "${flags[@]}" -c "$src/ninfer_$name.cpp" -o "$out/$name.o"
done
if [[ ${3:-} == --compile-only ]]; then exit 0; fi
python3 - "$out" <<'PY'
import os, pathlib, shlex, subprocess, sys
out = pathlib.Path(sys.argv[1])
cmd = subprocess.check_output(["ninja", "-t", "commands", "apps/ninfer-perplexity"], text=True)
line = shlex.split(cmd.splitlines()[-1])
libs = line[line.index("apps/ninfer-perplexity")+1:]
if libs[-2:] == ["&&", ":"]:
    libs = libs[:-2]
assert "src/runtime/libninfer_engine.a" in libs
# Cross-link against the target's libm if its glibc predates the build host.
if path := os.environ.get("TARGET_LIBM"):
    libs[libs.index("-lm")] = str(pathlib.Path(path).resolve(strict=True))
for name in ("ids", "panel"):
    binfile = out / ("ninfer_all_" + name)
    wrap = ["-Wl,--wrap=_ZN6ninfer3ops15target_logprobsERKNS_6TensorES3_iRS1_P11CUstream_st"] if name == "panel" else []
    subprocess.run(["g++-13", "-o", binfile, out/(name+".o"), *wrap, *libs], check=True)
    subprocess.run(["sha256sum", binfile], check=True)
PY
