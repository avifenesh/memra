"""Compile on the sponsored SM120a host and record per-kernel register and spill resources."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def compile_operator(directory):
    files = (
        "probe.cu",
        "solo_gemv_trial.cuh",
        "solo_gemv_control.cuh",
        "inkling2_bf16_blocks.cuh",
    )
    identity = sha256(
        b"".join((directory / name).read_bytes() for name in files)
    ).hexdigest()[:16]
    assert directory.name == "solo-gemv-build-" + identity
    nvcc = "/usr/local/cuda/bin/nvcc"
    flags = ["-O3", "-std=c++17", "-arch=sm_120a", "--shared", "-Xcompiler=-fPIC"]
    binary = directory / "operator.so"
    subprocess.run(
        [nvcc, *flags, str(directory / "probe.cu"), "-o", str(binary)], check=True
    )
    text = subprocess.check_output(
        ["/usr/local/cuda/bin/cuobjdump", "--dump-resource-usage", binary], text=True
    )
    kernel = None
    resources = {}
    for line in text.splitlines():
        if "Function " in line:
            kernel = line.split("Function ", 1)[1].strip().rstrip(":")
        if (
            kernel
            and ("solo_gemv_trial" in kernel or "gemv_bf16_kernel" in kernel)
            and "REG:" in line
        ):
            resources[kernel] = line.strip()
            kernel = None
    assert len(resources) == 24 and all("LOCAL:0" in r for r in resources.values())
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    return dict(
        directory=str(directory),
        flags=flags,
        nvcc=subprocess.check_output([nvcc, "--version"], text=True).strip(),
        sources={n: digest(directory / n) for n in files},
        binary_sha256=digest(binary),
        resources=resources,
    )


if __name__ == "__main__":
    print(json.dumps(compile_operator(Path(sys.argv[1])), indent=2))
