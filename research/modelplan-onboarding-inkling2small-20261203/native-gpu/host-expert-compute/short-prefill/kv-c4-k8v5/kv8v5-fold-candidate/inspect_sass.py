"""Compare aligned Q5 fold instruction loops in the matched SM120a builds."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


CUOBJDUMP = "/usr/local/cuda-13.1/bin/cuobjdump"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(path, bits):
    symbols = subprocess.check_output([CUOBJDUMP, "--dump-elf-symbols", path], text=True)
    symbols = {row.split()[-1] for row in symbols.splitlines() if "STO_ENTRY" in row and
               f"attn_fold_kernelILb1ENS_12Ink2gQ{bits}GroupELb0" in row}
    symbol, = symbols
    sass = subprocess.check_output([CUOBJDUMP, "--dump-sass", "--function", symbol, path], text=True)
    instructions = [(int(addr, 16), " ".join(op.split())) for addr, op in
                    re.findall(r"/\*([0-9a-f]+)\*/\s+([^/\n]*?)\s*;", sass)]
    assert instructions and all(a == 16 * i for i, (a, _) in enumerate(instructions))
    loops = []
    for end, op in instructions:
        branch = re.search(r"\bBRA(?:\.U)?\s+(?:[^ ,]+,\s*)?0x([0-9a-f]+)", op)
        if not branch:
            continue
        start = int(branch[1], 16)
        if start >= end:
            continue
        body = [instr for _, instr in instructions[start // 16:end // 16 + 1]]
        fmas = sum("DFMA " in instr for instr in body)
        loads = sum(bool(re.search(r"\bLDG[\w.]*\.(?:U8|S8)\b", instr)) for instr in body)
        if fmas and loads:
            loops.append(dict(start=start, end=end, instructions=len(body), dfma=fmas, byte_loads=loads))
    inner = [outer for outer in loops if not any(outer != nested and outer["start"] <= nested["start"]
             and outer["end"] >= nested["end"] for nested in loops)]
    assert inner
    return dict(instruction_text_sha256=hashlib.sha256("\n".join(op for _, op in instructions).encode()).hexdigest(),
                kernel_instructions=len(instructions), innermost_byte_load_dfma_loops=inner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("original", "control", "candidate", "patch"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    paths = {arm: getattr(args, arm) for arm in ("original", "control", "candidate")}
    result = dict(native_parent="a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e", target="sm_120a",
                  nvcc_release="13.1.115", flags=["-O3", "-std=c++17", "-arch=sm_120a", "--shared",
                  "-Xcompiler=-fPIC", "--cudart=shared"], patch_sha256=sha(args.patch),
                  library_sha256={key: sha(path) for key, path in paths.items()},
                  batched_noncompact={key: {f"V{bits}": inspect(path, bits) for bits in (8, 5)}
                                      for key, path in paths.items()})
    baseline = result["batched_noncompact"]["control"]
    assert baseline == result["batched_noncompact"]["original"]
    assert baseline["V8"] == result["batched_noncompact"]["candidate"]["V8"]
    print(json.dumps(result, indent=2))
