"""Compare actual instruction encodings and resources in sponsor, operator and serving images."""

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

TOOL = "/usr/local/cuda-13.1/bin/cuobjdump"
SERIAL = {
    "score": "ink2g_attn_scores_kernelILb1ENS_12Ink2gQ8GroupELb0E",
    "fold": "ink2g_attn_fold_kernelILb1ENS_12Ink2gQ8GroupELb0E",
}
JOINT = {"joint_score": "ragged_q8_scoresE", "joint_fold": "ragged_q8_foldE"}


def kernels(image, names):
    symbols = subprocess.check_output([TOOL, "--dump-resource-usage", image], text=True)
    results = {}
    for role, fragment in names.items():
        matched = re.findall(
            r" Function (\S*" + fragment + r"\S*):\n\s+([^\n]+)", symbols
        )
        assert len(matched) == 1, (role, matched)
        name, resources = matched[0]
        assembly = subprocess.run(
            [TOOL, "--dump-sass", "--function", name, image],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        words = re.findall(r"/\* 0x([a-f0-9]{16}) \*/", assembly)
        assert len(words) > 100 and len(words) % 2 == 0
        results[role] = dict(
            sass_sha256=sha256(bytes.fromhex("".join(words))).hexdigest(),
            instructions=len(words) // 2,
            resources=resources.strip(),
        )
    return results


def check(bench, build_dir):
    archived = bench / "wide-decode/serving-build/embedded.bin"
    grouped = (
        bench
        / "grouped-tiles/serving-9d627ba648677ba8068e16a79de40760134731d8/embedded.bin"
    )
    op = bench / "ragged-attention/attention.so"
    candidate = build_dir / "embedded.bin"
    expected = {
        archived: "67509eeb9852402a0ece125a8820064b2e207645521575f824dcb003dbb8ed92",
        grouped: "6f17db58e033a085ad32e038ceed01485d85f480af699738f6df9d703a15498a",
        op: "01d0d51309f5dee99d541a80fa29d0b0e93403ed7cc49e2df91af663f879bcd8",
        candidate: json.loads((build_dir / "build.json").read_bytes())[
            "cuda_image_sha256"
        ],
    }
    assert all(
        sha256(path.read_bytes()).hexdigest() == digest
        for path, digest in expected.items()
    )
    a = kernels(archived, SERIAL)
    b = kernels(grouped, SERIAL)
    c = kernels(op, JOINT)
    d = kernels(candidate, {**SERIAL, **JOINT})
    return dict(
        hashes={str(p.relative_to(bench)): h for p, h in expected.items()},
        archived_controls=a,
        grouped_controls=b,
        gpu_operator=c,
        new_serving=d,
        unchanged_vs_archived={
            k: d[k]["sass_sha256"] == a[k]["sass_sha256"] for k in SERIAL
        },
        unchanged_vs_grouped={
            k: d[k]["sass_sha256"] == b[k]["sass_sha256"] for k in SERIAL
        },
        same_as_standalone_operator={
            k: d[k]["sass_sha256"] == c[k]["sass_sha256"] for k in JOINT
        },
    )


if __name__ == "__main__":
    bench, build, out = map(Path, sys.argv[1:])
    out.write_text(json.dumps(check(bench, build), indent=2) + "\n")
