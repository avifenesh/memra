"""Build the production CUDA launchers from two immutable source revisions on the Linux CPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PARENT = "06dd0ccda2eb5ce0d1f2d33fa68603ba825e5f58"
FILE = "crates/memra-engine/cu/inkling2_gpu.cu"


def between(text, start, stop):
    assert text.count(start) == text.count(stop) == 1, (start, stop)
    return text[text.index(start):text.index(stop)]


def build(repo, out):
    commit = (out / "native.commit").read_text().strip()
    parent = subprocess.check_output(["git", "rev-parse", commit + "^"], cwd=repo, text=True).strip()
    assert parent == PARENT
    records = {}
    for arm, rev in (("scalar", parent), ("joint", commit)):
        native = subprocess.check_output(["git", "show", rev + ":" + FILE], cwd=repo, text=True)
        first = ("__device__ __forceinline__ void ink2g_heads_row(" if arm == "joint"
                 else "__global__ void ink2g_heads_kernel(")
        source = "#include <cuda_runtime.h>\n#include <stdint.h>\n#include <math.h>\n"
        assert "#define INK2G_MAX_KERNEL 8\n" in native
        source += "#define INK2G_MAX_KERNEL 8\nnamespace {\n"
        source += between(native, "__device__ __forceinline__ double ink2g_block_sum(",
                          "__device__ __forceinline__ double ink2g_block_max(")
        source += between(native, first, "// ---- relative-bias attention with the per-query sink")
        rc = native.index("int ink2g_rc() {")
        source += native[rc:native.index("\n}", rc) + 2] + '\n}\nextern "C" {\n'
        source += between(native, "int memra_ink2g_heads(", "int memra_ink2g_conv_prefix(") + "\n}\n"
        cu = out / (arm + ".cu")
        lib = out / (arm + ".so")
        cu.write_text(source)
        flags = ["-ccbin", "/usr/bin/g++-14", "-O3", "-std=c++17", "-arch=sm_120a",
                 "-Xcompiler=-fPIC", "-Xptxas=-v", "--shared", "--cudart=shared",
                 "-Xlinker=-rpath", "-Xlinker=/usr/local/cuda/lib64"]
        proc = subprocess.run(["/usr/local/cuda-13.1/bin/nvcc", *flags, str(cu), "-o", str(lib)],
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)
        (out / (arm + "-ptxas.log")).write_text(proc.stderr)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        records[arm] = dict(commit=rev, source_sha256=hashlib.sha256(native.encode()).hexdigest(),
                            extracted_sha256=hashlib.sha256(source.encode()).hexdigest(),
                            binary_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(), flags=flags)
    (out / "operator-build.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    build(*(Path(s).resolve() for s in sys.argv[1:]))
