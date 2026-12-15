"""Compare every token ring to ExLlamaV3's standalone PyTorch codec on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

import torch
from safetensors import safe_open


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "codec", "binary"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    ref = runpy.run_path(str(args.codec))
    table = ref["mul1_codebook"]("cpu")
    key = "model.language_model.embed_tokens."
    files = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    assert files[key + "signs"] == files[key + "trellis"]
    with safe_open(args.model / files[key + "signs"], framework="pt", device="cpu") as f:
        signs = f.get_tensor(key + "signs")
        rows = f.get_tensor(key + "trellis")
    assert signs.dtype == torch.float16 and tuple(signs.shape) == (8, 256)
    assert rows.dtype == torch.int16 and tuple(rows.shape) == (248320, 776)
    raw_signs = signs.numpy().tobytes()
    data = hashlib.sha256(raw_signs)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    mismatches = 0
    worst = 0.
    for start in range(0, len(rows), 1024):
        packed = rows[start:start + 1024]
        raw = packed.numpy().tobytes()
        data.update(raw)
        native = subprocess.run([args.binary.resolve()], input=raw_signs + raw,
                                stdout=subprocess.PIPE, check=True).stdout
        actual = torch.frombuffer(bytearray(native), dtype=torch.float32).view(-1, 256)
        expected = ref["dequant_rows"](packed.reshape(-1, 97), 6, table,
                                      signs=signs.repeat(len(packed), 1))
        assert actual.shape == expected.shape and torch.isfinite(actual).all() and torch.isfinite(expected).all()
        hashes[0].update(native)
        hashes[1].update(expected.numpy().tobytes())
        mismatches += (actual.view(torch.int32) != expected.view(torch.int32)).sum().item()
        worst = max(worst, (actual - expected).abs().max().item())
    print(json.dumps(dict(rows=len(rows), elements=len(rows)*2048, mismatches=mismatches, max_abs=worst,
                          native=hashes[0].hexdigest(), reference=hashes[1].hexdigest(),
                          packed=data.hexdigest(), codec=digest(args.codec), binary=digest(args.binary),
                          manifest=digest(args.model / "MANIFEST.sha256"), torch=torch.__version__), indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
