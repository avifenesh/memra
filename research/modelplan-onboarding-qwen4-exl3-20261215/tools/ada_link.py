"""Finish a delta-staged checkpoint without copying its shared 20 GB PLE file."""
import argparse
import hashlib
import os
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_manifest(root, expected):
    path = root / "MANIFEST.sha256"
    if digest(path) != expected:
        raise ValueError(f"wrong manifest: {path}")
    return {name: h for h, name in
            (line.split("  ", 1) for line in path.read_text().splitlines())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("published", type=Path)
    p.add_argument("candidate", type=Path)
    a = p.parse_args()
    base = read_manifest(a.published, "4e8f6e748ae644b773321b11501eb954c24095cdac506a6bba83fc08dbaf4571")
    target = read_manifest(a.candidate, "ad610adc0a86c6988079cc009ac8564fbcac23b08a0a49d5d7ae9ef0d0c3e6e1")
    linked = 0
    for name, h in target.items():
        path = a.candidate / name
        if not path.exists() and base.get(name) == h:
            os.link(a.published / name, path)
            linked += 1
        if digest(path) != h:
            raise ValueError(f"invalid file: {path}")
        print(f"{name}: OK", flush=True)
    if set(q.name for q in a.candidate.glob("*.safetensors")) != {k for k in target if k.endswith(".safetensors")}:
        raise ValueError("unexpected shard")
    print(f"{len(target)} verified, {linked} linked")


if __name__ == "__main__":
    main()
