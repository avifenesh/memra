"""Build and inspect the six SM120a kernels on the sponsored host."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def sources(folder):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())
            if p.suffix in (".cu", ".cuh", ".inc")}


def signature(name):
    return sha256(json.dumps(name, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build(root, disasm):
    manifest = sources(root)
    assert root.name == "four-row-register-build-" + signature(manifest)[:16]
    flags = ["-O3", "-std=c++17", "-arch=sm_120a", "--shared", "-Xcompiler=-fPIC"]
    so = root / "operator.so"
    nvcc = "/usr/local/cuda/bin/nvcc"
    subprocess.run([nvcc, *flags, str(root / "operators.cu"), "-o", str(so)], check=True)
    env = dict(os.environ, PATH=str(disasm.parent) + os.pathsep + os.environ["PATH"],
               NVDISASM_PATH=str(disasm.parent))
    cuobjdump = "/usr/local/cuda/bin/cuobjdump"
    sass = subprocess.check_output([cuobjdump, "--dump-sass", so], text=True, env=env)
    usage = subprocess.check_output([cuobjdump, "--dump-resource-usage", so], text=True, env=env)
    names = r"(register_rowsILi[48]ELi[12]EE|ink2g_bf16_shared_rows_kernelILi4ELi0ELb[01]EE)"
    ops, resources = {}, {}
    symbol = None
    for line in sass.splitlines():
        if "Function :" in line:
            match = re.search(names, line)
            symbol = match[0] if match else None
            if symbol:
                ops[symbol] = Counter()
        elif symbol:
            match = re.search(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b", line)
            if match:
                ops[symbol][match[1]] += 1
    for line in usage.splitlines():
        if "Function " in line:
            match = re.search(names, line)
            symbol = match[0] if match else None
        elif symbol and "REG:" in line:
            resources[symbol] = line.strip()
            symbol = None
    assert len(ops) == 6 and set(resources) == set(ops)
    return dict(directory=str(root), binary_sha256=sha256(so.read_bytes()).hexdigest(), sources=manifest,
                flags=flags, resources=resources, instructions={n: dict(v) for n, v in ops.items()},
                disassembler_sha256=sha256(disasm.read_bytes()).hexdigest(), sass_sha256=sha256(sass.encode()).hexdigest(),
                compiler=subprocess.check_output([nvcc, "--version"], text=True).strip())


if __name__ == "__main__":
    print(json.dumps(build(*map(Path, sys.argv[1:])), indent=2))
