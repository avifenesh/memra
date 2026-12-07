"""Compare offline CUDA device sections in the actual parent and handoff executables."""

import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def image_sections(path):
    raw = path.read_bytes()
    assert raw[:6] == b"\x7fELF\x02\x01"
    header = struct.unpack_from("<HHIQQQIHHHHHH", raw, 16)
    assert header[1] == 190 and header[10] == 64  # EM_CUDA, ELF64 section headers
    table = [
        struct.unpack_from("<IIQQQQIIQQ", raw, header[5] + 64 * i)
        for i in range(header[11])
    ]
    name_offset, name_length = table[header[12]][4:6]
    names = raw[name_offset : name_offset + name_length]
    selected = []
    for start, _, flags, _, offset, size, _, info, _, _ in table:
        name = names[start : names.index(b"\0", start)].decode()
        if (
            name.startswith((".text.", ".nv.info.", ".nv.constant", ".nv.shared."))
            or name == ".nv.info"
        ):
            payload = (
                raw[offset : offset + size]
                if not name.startswith(".nv.shared.")
                else b""
            )
            selected.append((name, flags, info, size, digest(payload)))
    return selected


def inventory(executable):
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run(
            [
                "/usr/local/cuda-13.1/bin/cuobjdump",
                "--extract-elf",
                "all",
                str(executable),
            ],
            cwd=temp,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        images = list(Path(temp).glob("*.sm_120a.cubin"))
        groups = [sorted(image_sections(path)) for path in images]
    assert any(row[0].startswith(".text.") for group in groups for row in group)
    group_hashes = sorted(digest(json.dumps(g).encode()) for g in groups)
    classes = {}
    for prefix in (".text.", ".nv.info", ".nv.constant", ".nv.shared."):
        rows = sorted(r for g in groups for r in g if r[0].startswith(prefix))
        # NVCC includes build-directory hashes in anonymous namespace symbols.
        # Keep the translation unit name and mangled function signature.
        canonical = sorted(
            (
                re.sub(
                    r"(_GLOBAL__N__)[0-9a-f]{8}(_\d+_\w+?_cu_)[0-9a-f]{8}",
                    r"\1HASH\2HASH",
                    r[0],
                ),
                r[3],
                r[4],
            )
            for r in rows
        )
        classes[prefix] = dict(
            count=len(rows),
            canonical_symbol_payload_sha256=digest(json.dumps(canonical).encode()),
            payload_multiset_sha256=digest(
                json.dumps(sorted((r[3], r[4]) for r in rows)).encode()
            ),
            bytes_sha256=digest(
                json.dumps([(r[0], r[3], r[4]) for r in rows]).encode()
            ),
            section_attributes_sha256=digest(
                json.dumps([r[:4] for r in rows]).encode()
            ),
        )
    return dict(
        binary_sha256=digest(executable.read_bytes()),
        cubins=len(groups),
        text_sections=sum(r[0].startswith(".text.") for g in groups for r in g),
        selected_sections=sum(map(len, groups)),
        selected_sections_sha256=digest(json.dumps(group_hashes).encode()),
        classes=classes,
    )


if __name__ == "__main__":
    parent, child = [inventory(Path(s).resolve(strict=True)) for s in sys.argv[1:]]
    print(
        json.dumps(
            dict(
                parent=parent,
                child=child,
                raw_selected_sections_identical=parent["selected_sections_sha256"]
                == child["selected_sections_sha256"],
                canonical_symbol_payloads_identical=all(
                    parent["classes"][key]["canonical_symbol_payload_sha256"]
                    == child["classes"][key]["canonical_symbol_payload_sha256"]
                    for key in parent["classes"]
                ),
            ),
            indent=2,
        )
    )
