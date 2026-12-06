"""Materialize complete byte-identical Mel experts as a standard file-backed safetensors shard."""

import hashlib
import json
import os
import re
import struct
from contextlib import ExitStack

TENSOR = re.compile(
    r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w[123])\.(trellis|suh|svh|mul1)$"
)


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def packed(source, dest, manifest, headers, count):
    requested = {
        (e["layer"], e["expert"]): e
        for e in manifest["experts"]
        if e["min_slots_per_layer"] <= count
    }
    assert len(requested) == 48 * count
    return pack_selected(source, dest, requested, headers, manifest["policies"][str(count)]["moved_payload_bytes"])


def pack_selected(source, dest, requested, headers, expected_payload_bytes):
    if any(dest.iterdir()) or not requested:
        raise ValueError("expert backing requires an empty directory and a nonempty expert set")
    fields = {key: [] for key in requested}
    index = source / "model.safetensors.index.json"
    model_index = json.loads(index.read_bytes())["weight_map"]
    with ExitStack() as opened:
        handles = {}
        for name in sorted(
            {f for e in requested.values() for f, _, _, _ in e["ranges"]}
        ):
            f = opened.enter_context((source / name).open("rb", buffering=0))
            handles[name] = f
            (length,) = struct.unpack("<Q", f.read(8))
            assert 0 < length <= 100_000_000
            raw = f.read(length)
            assert hashlib.sha256(raw).hexdigest() == headers[name]
            for tensor, info in json.loads(raw).items():
                match = TENSOR.fullmatch(tensor)
                if not match:
                    continue
                key = tuple(map(int, match.groups()[:2]))
                if key not in requested:
                    continue
                assert model_index[tensor] == name
                lo, hi = info["data_offsets"]
                fields[key].append(
                    (
                        match.group(4) == "mul1",
                        name,
                        8 + length + lo,
                        hi - lo,
                        tensor,
                        info,
                    )
                )
        selected = {}
        order = []
        size = 0
        payload = 0
        for key in sorted(requested):
            row = sorted(fields[key])
            assert len(row) == 12 and sum(v[0] for v in row) == 3
            for marker, filename, lo, n, tensor, geometry in row:
                if not marker:
                    payload += n
                selected[tensor] = {
                    "dtype": geometry["dtype"],
                    "shape": geometry["shape"],
                    "data_offsets": [size, size + n],
                }
                size += n
                order.append((key, marker, filename, lo, n, tensor))
        assert payload == expected_payload_bytes
        outname = "experts.safetensors"
        output = dest / outname
        raw = json.dumps(selected, separators=(",", ":")).encode()
        raw += b" " * ((-(8 + len(raw))) % 4096)
        with output.open("xb", buffering=1 << 20) as target:
            target.write(struct.pack("<Q", len(raw)))
            target.write(raw)
            proofs = {
                key: [hashlib.sha256() for _ in e["ranges"]]
                for key, e in requested.items()
            }
            covered = {key: [0] * len(e["ranges"]) for key, e in requested.items()}
            for key, marker, name, lo, n, _ in order:
                digest = None
                if not marker:
                    matches = [
                        j
                        for j, (f, at, w, _) in enumerate(requested[key]["ranges"])
                        if f == name and at <= lo and lo + n <= at + w
                    ]
                    assert len(matches) == 1
                    j = matches[0]
                    assert lo == requested[key]["ranges"][j][1] + covered[key][j]
                    covered[key][j] += n
                    digest = proofs[key][j]
                done = 0
                while done < n:
                    data = os.pread(
                        handles[name].fileno(), min(n - done, 2 << 20), lo + done
                    )
                    if not data:
                        raise ValueError(f"incomplete donor payload {name}+{lo}")
                    target.write(data)
                    done += len(data)
                    if digest is not None:
                        digest.update(data)
            for key, owner in requested.items():
                for j, (_, _, n, expected) in enumerate(owner["ranges"]):
                    if covered[key][j] != n or proofs[key][j].hexdigest() != expected:
                        raise ValueError(
                            "donor payload differs from authenticated checkpoint"
                        )
            target.flush()
            os.fsync(target.fileno())
    overlay_index = dest / "model.safetensors.index.json"
    overlay_index.write_text(
        json.dumps(
            {"weight_map": dict.fromkeys(selected, outname)}, separators=(",", ":")
        )
        + "\n"
    )
    receipt = {
        "format": "memra-exl3-expert-backing-v1",
        "base_index_sha256": file_digest(index),
        "index_sha256": file_digest(overlay_index),
        "experts": sorted(requested),
        "shards": {
            outname: {
                "file_bytes": output.stat().st_size,
                "sha256": file_digest(output),
            }
        },
    }
    (dest / "memra-exl3-expert-overlay.json").write_text(
        json.dumps(receipt, separators=(",", ":")) + "\n"
    )
    return {
        "count": len(requested),
        "planes": len(selected),
        "payload_bytes": payload,
        "backing_file_bytes": output.stat().st_size,
        "shard_sha256": receipt["shards"][outname]["sha256"],
    }
