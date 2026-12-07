"""Reproduce the four-row CPU oracle from the previously verified local checkpoint inputs."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SOLO = HERE.parent / "c1-q8-gemv"


def prepare(local, output):
    fixture = json.loads((HERE / "fixtures.json").read_bytes())
    source = SOLO / "run.py"
    expected = json.loads((SOLO / "files.json").read_bytes())
    assert sha256(source.read_bytes()).hexdigest() == expected["run.py"]
    original = json.loads((SOLO / "fixtures.json").read_bytes())
    assert all(original["weights"][role] == v for role, v in fixture["weights"].items())
    assert sha256((local / "gate.bf16").read_bytes()).hexdigest() == fixture["weights"]["gate"]["receipt"]["source_sha256"]
    spec = importlib.util.spec_from_file_location("verified_projection_reference", source)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    with tempfile.TemporaryDirectory() as folder:
        base.HERE = Path(folder)
        shutil.copyfile(HERE / "fixtures.json", base.HERE / "fixtures.json")
        shutil.copyfile(SOLO / "reference.cpp", base.HERE / "reference.cpp")
        base.cpu_reference(local, output)

if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
