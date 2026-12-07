"""Reuse the sealed first trial's exact allocation, launch timing and numeric validation code."""

from hashlib import sha256
import gzip
import json
from pathlib import Path
import shutil
import sys


def compose(base, here, output):
    original = (base / "probe.cu").read_bytes()
    build = json.loads((base / "build.json").read_bytes())
    assert sha256(original).hexdigest() == build["sources"]["probe.cu"]
    text = original.decode()
    end_setup = "constexpr int Arms = 7;"
    timing = "// Returns every timed kernel interval"
    assert text.count(end_setup) == text.count(timing) == 1
    output.mkdir(exist_ok=True, parents=True)
    (output / "common_setup.cuh").write_text(text[: text.index(end_setup)])
    (output / "common_timing.cuh").write_text(text[text.index(timing) :])
    for name in (
        "inkling2_bf16_blocks.cuh",
        "solo_gemv_control.cuh",
        "solo_gemv_trial.cuh",
    ):
        path = base / name
        payload = (
            path.read_bytes()
            if path.is_file()
            else gzip.decompress((base / (name + ".gz")).read_bytes())
        )
        assert sha256(payload).hexdigest() == build["sources"][name]
        (output / name).write_bytes(payload)
    for name in ("vector_probe.cu", "vector_input.cuh"):
        shutil.copyfile(here / name, output / name)
    files = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.iterdir())
        if p.suffix in {".cu", ".cuh"}
    }
    return dict(
        parent_binary_sha256=build["binary_sha256"],
        parent_source_sha256=build["sources"]["probe.cu"],
        files=files,
    )


if __name__ == "__main__":
    print(json.dumps(compose(*map(Path, sys.argv[1:])), indent=2))
