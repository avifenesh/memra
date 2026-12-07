"""Build the vectorized shared-input kernels and verify their emitted SM120a instructions."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def build(root, tool):
    digest = lambda p: sha256(p.read_bytes()).hexdigest()
    source = {
        p.name: digest(p) for p in sorted(root.iterdir()) if p.suffix in {".cu", ".cuh"}
    }
    identity = sha256(
        json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    assert root.name == "solo-gemv-vector-build-" + identity
    nvcc = "/usr/local/cuda/bin/nvcc"
    flags = ["-O3", "-std=c++17", "-arch=sm_120a", "--shared", "-Xcompiler=-fPIC"]
    out = root / "operator.so"
    subprocess.run(
        [nvcc, *flags, str(root / "vector_probe.cu"), "-o", str(out)], check=True
    )
    os.environ["PATH"] = str(tool.parent) + os.pathsep + os.environ["PATH"]
    os.environ["NVDISASM_PATH"] = str(tool.parent)
    cu = "/usr/local/cuda/bin/cuobjdump"
    sass = subprocess.check_output([cu, "--dump-sass", out], text=True)
    resources = subprocess.check_output([cu, "--dump-resource-usage", out], text=True)
    instructions = {}
    current = None
    for line in sass.splitlines():
        if "Function :" in line:
            match = re.search(r"solo_gemv_vectorILi(9|12)ELi(\d+)ELi(\d+)EE", line)
            current = match[0] if match else None
            if current:
                instructions[current] = Counter()
        elif current:
            op = re.search(
                r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b", line
            )
            if op:
                instructions[current][op[1]] += 1
    matched = {}
    symbol = None
    for line in resources.splitlines():
        if "Function " in line:
            match = re.search(r"solo_gemv_vectorILi(9|12)ELi(\d+)ELi(\d+)EE", line)
            symbol = match[0] if match else None
        if symbol and "REG:" in line:
            assert "LOCAL:0" in line and "STACK:0" in line
            matched[symbol] = line.strip()
            symbol = None
    assert len(instructions) == 6 and set(instructions) == set(matched)
    for symbol, ops in instructions.items():
        assert ops["LDS.128"] > 0 and ops["STS.128"] > 0, (symbol, ops)
    return dict(
        directory=str(root),
        binary_sha256=digest(out),
        sources=source,
        resources=matched,
        vector_instructions={
            k: {
                op: v
                for op, v in ops.items()
                if op.startswith(("LDS", "STS", "FFMA", "LDG"))
            }
            for k, ops in instructions.items()
        },
        flags=flags,
        nvcc=subprocess.check_output([nvcc, "--version"], text=True).strip(),
        nvdisasm_sha256=digest(tool),
        sass_sha256=sha256(sass.encode()).hexdigest(),
    )


if __name__ == "__main__":
    print(json.dumps(build(*map(Path, sys.argv[1:])), indent=2))
