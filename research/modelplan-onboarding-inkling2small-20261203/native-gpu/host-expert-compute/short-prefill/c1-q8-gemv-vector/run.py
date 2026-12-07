"""Run the vector-layout experiment through the verified solo projection harness."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
PARENT = "2cb3054ada7bc70d6fe7e53e76708569702bd129dfa576803faa7afe6c7fc58f"
ARMS = (
    "stock",
    "scalar_transpose_paired",
    "vector_transpose_paired",
    "vector_two_warps_per_row",
    "vector_four_warps_per_row",
)


def main(package):
    parent = HERE.parent / ("memra-mel-c1-q8-gemv-" + PARENT[:16])
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(parent / "files.json") == PARENT
    source = parent / "run.py"
    assert sha(source) == json.loads((parent / "files.json").read_bytes())["run.py"]
    spec = importlib.util.spec_from_file_location("scalar_run", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert sha(HERE / "fixtures.json") == sha(parent / "fixtures.json") and sha(
        HERE / "cpu-proof.json"
    ) == sha(parent / "cpu-proof.json")
    mod.HERE, mod.ARMS = HERE, ARMS
    mod.main(package)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception:
        out = HERE.parent.parent / "results" / HERE.name
        out.mkdir(exist_ok=True, parents=True)
        p = out / "solo-gemv-error.pending"
        p.write_text(
            json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
            + "\n"
        )
        p.replace(out / "solo-gemv-error.json")
        raise
