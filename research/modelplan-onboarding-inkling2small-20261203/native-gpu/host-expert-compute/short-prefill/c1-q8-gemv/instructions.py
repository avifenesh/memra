"""Count emitted instructions in each exact native/experimental SM120a kernel; no GPU work is launched."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys


def audit(binary, expected):
    assert sha256(binary.read_bytes()).hexdigest() == expected
    run = subprocess.check_output(
        ["/usr/local/cuda/bin/cuobjdump", "--dump-sass", binary], text=True
    )
    arms = {}
    current = None
    for line in run.splitlines():
        if "Function :" in line:
            current = None
            symbol = line.split("Function :", 1)[1].strip()
            target = re.search(
                r"solo_gemv_trialILi(9|12)ELi(\d+)ELi(\d+)ELb([01])ELb([01])E", symbol
            )
            stock = re.search(r"ink2g_gemv_bf16_kernelILi(9|12)ELb1E", symbol)
            if target:
                it, rows, warps, transpose, pair = map(int, target.groups())
                current = (
                    f"k{it * 512}_r{rows}_w{warps}_transpose{transpose}_pair{pair}"
                )
            elif stock:
                current = "stock_k" + str(int(stock[1]) * 512)
            if current is not None:
                assert current not in arms
                arms[current] = Counter()
        elif current is not None:
            op = re.search(
                r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b", line
            )
            if op:
                arms[current][op[1]] += 1
    assert len(arms) == 14, len(arms)
    summary = {}
    for arm, counts in arms.items():
        assert any(op.startswith("LDS") for op in counts) and any(
            op.startswith("FFMA") for op in counts
        )
        related = {
            op: count
            for op, count in sorted(counts.items())
            if op.startswith(("LDS", "STS", "LDG", "LDC", "FFMA", "FADD", "LDL", "STL"))
        }
        summary[arm] = dict(
            static_instructions=sum(counts.values()), memory_and_fp32=related
        )
    return dict(
        binary_sha256=expected,
        disassembly_sha256=sha256(run.encode()).hexdigest(),
        kernels=summary,
        scope="Static SM120a assembly counts for the two deployed widths. Repeated instructions in loops, predication, hardware bank conflicts and dynamic instruction counts are not represented.",
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2]), indent=2))
