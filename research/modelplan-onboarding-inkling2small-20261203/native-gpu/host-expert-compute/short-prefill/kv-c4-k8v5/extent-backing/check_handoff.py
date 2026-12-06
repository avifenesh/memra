"""Exercise Memra's open mmap across the two sparse tmpfs stages on actual expert weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from qualify_overlay import write_at
from study import read, save, sha
from whole_experts import charge


def main(root, backing, native):
    sample = root / "sample-materialization"
    source, overlay, ids = sample / "base", sample / "verified-overlay", sample / "ids.txt"
    selected = [tuple(map(int, row.split())) for row in ids.read_text().splitlines()]
    with np.load(root / "expert-ranges.npz", allow_pickle=False) as g:
        ranges = {}
        for pair in selected:
            for f, a, b in g["runs"][pair]:
                ranges.setdefault(str(g["files"][f]), []).append((int(a), int(b)))
    original = read(backing / "candidate/placement.json")
    files = {r["file"]:r for r in original["shards"]}
    index = read(source / "model.safetensors.index.json")["weight_map"]
    expected = hashlib.sha256()
    by_file = {}
    for l, e in selected:
        for projection in ("w1", "w3", "w2"):
            for field in ("trellis", "suh", "svh", "mul1"):
                name = f"model.llm.layers.{l}.mlp.experts.{e}.{projection}.{field}"
                shard = index[name]
                with (source / shard).open("rb") as stream:
                    if shard not in by_file:
                        n = int.from_bytes(stream.read(8), "little")
                        by_file[shard] = (n + 8, json.loads(stream.read(n)))
                    offset, tensors = by_file[shard]
                    a, b = tensors[name]["data_offsets"]
                    payload = os.pread(stream.fileno(), b-a, offset+a)
                    assert len(payload) == b-a
                    expected.update(payload)
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="memra-inkling-handoff-") as tmp:
        base = Path(tmp)
        assert base.stat().st_dev != (overlay / "experts.safetensors").stat().st_dev
        shutil.copyfile(source / "model.safetensors.index.json", base / "model.safetensors.index.json")

        def stage(boot):
            observed = 0
            for name, row in files.items():
                path = base / name
                spans = row["header_and_marker_ranges"] + (ranges.get(name, []) if boot else [])
                with path.open("wb", buffering=0) as dest, (source / name).open("rb") as src:
                    dest.truncate(row["bytes"])
                    for a, b in spans:
                        pos = a
                        while pos < b:
                            data = os.pread(src.fileno(), min(4 << 20, b-pos), pos)
                            assert data
                            write_at(dest.fileno(), pos, data)
                            pos += len(data)
                allocated = path.stat().st_blocks * 512
                assert allocated == charge(spans), (name, allocated, charge(spans))
                observed += allocated
            return observed

        before = stage(True)
        inodes = {n:(base/n).stat().st_ino for n in files}
        with subprocess.Popen([native, base, overlay, ids], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                initial = proc.stdout.readline().strip()
                assert initial == expected.hexdigest()
                after = stage(False)
                assert inodes == {n:(base/n).stat().st_ino for n in files} and after < before
                final, _ = proc.communicate("host-ready\n", timeout=60)
                assert proc.returncode == 0 and final.strip() == initial
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    save(root / "sample-handoff.json", dict(native_binary_sha256=sha(native), sample_sha256=sha(root/"sample-verification.json"),
         selected=selected, checked_planes=12*len(selected), all_shard_inodes_preserved=len(inodes),
         weight_and_marker_stream_sha256=initial, tmpfs_boot_bytes=before, tmpfs_after_handoff_bytes=after,
         tmpfs_released_bytes=before-after, identical_disk_tensor_bytes_after_release=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "backing", "native"):
        parser.add_argument(k, type=Path)
    main(**vars(parser.parse_args()))
