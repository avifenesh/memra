"""Encode every MUL1 state with the checkpoint's binary16 fused affine transform."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def half(bits):
    return np.array(bits, dtype="<u2").view("<f2").astype(np.float64)


def make_table():
    ids = np.arange(65536, dtype=np.uint32)
    hashed = ids * np.uint32(0x83DCD12D)
    sums = sum((hashed >> shift) & 255 for shift in (0, 8, 16, 24))
    # The operands are binary16; these exact products and sums fit in binary64.
    table = (half(0x6400 + sums) * half(0x1EEE) + half(0xC931)).astype("<f2")
    assert np.isfinite(table).all()
    return table


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    table = make_table()
    raw = table.tobytes()
    (directory / "mul1-fp16.bin").write_bytes(raw)
    (directory / "codebook-check.json").write_text(
        json.dumps(
            dict(
                entries=len(table),
                bytes=len(raw),
                sha256=sha256(raw).hexdigest(),
                distinct_outputs=int(len(np.unique(table))),
                minimum=float(table.min()),
                maximum=float(table.max()),
            ),
            indent=2,
        )
        + "\n"
    )
