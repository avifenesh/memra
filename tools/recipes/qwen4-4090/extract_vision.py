#!/usr/bin/env python3
"""Copy the BF16 vision tower (model.visual.*) out of a Qwen4 checkpoint into one
outside.safetensors. Standard library only: tensor bytes are copied as they are.

usage: extract_vision.py SRC_DIR OUT_FILE
"""
import json
import struct
import sys
from pathlib import Path


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(k for k in wmap if k.startswith("model.visual."))
    if not names:
        sys.exit("no model.visual.* tensors in " + str(src))
    meta, blobs, off = {}, [], 0
    for name in names:
        shard = src / wmap[name]
        h, base = header(shard)
        info = h[name]
        a, b = info["data_offsets"]
        with open(shard, "rb") as f:
            f.seek(base + a)
            data = f.read(b - a)
        meta[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    hb = json.dumps(meta, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for d in blobs:
            f.write(d)
    tmp.replace(out)
    print(f"{len(names)} tensors, {off / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
