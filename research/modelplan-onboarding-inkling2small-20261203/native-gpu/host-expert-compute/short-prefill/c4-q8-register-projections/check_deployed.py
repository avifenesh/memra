"""Verify the actual guest package, all fixture bytes and the operator ABI before acquiring CUDA."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys


def file_sha(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def check(folder, identity):
    spec = importlib.util.spec_from_file_location("deployed_four_rows", folder / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    helper, fixture, gold, build, fn = run.bind(identity)
    old = folder.parent / f"memra-mel-c1-q8-gemv-{run.PARENT[:16]}"
    for name, expected in run.read(old / "files.json").items():
        assert file_sha(old / name) == expected
    entries = [fixture["encoder"], fixture["inputs"], *(v["source"] for v in fixture["weights"].values() if "source" in v)]
    sources = {}
    for item in entries:
        directory = folder.parent / item["directory"]
        filename = item["filename"]
        assert file_sha(directory / "files.json") == item["package_sha256"]
        digest = file_sha(directory / filename)
        assert run.read(directory / "files.json")[filename] == digest == item["sha256"]
        sources[filename] = digest
    sources["gate.bf16"] = file_sha(folder / "gate.bf16")
    assert sources["gate.bf16"] == fixture["weights"]["gate"]["receipt"]["source_sha256"]
    assert fn(1, 1, 0, 0, None, None, None, 0, 0, None, None) == -1
    assert helper.suite_inputs and sum(r["outputs"] for r in gold["suites"].values()) == 138240
    return dict(package_sha256=identity, binary_sha256=build["binary_sha256"], raw_fixture_sha256=sources,
                cpu_proof_sha256=file_sha(folder / "cpu-proof.json"), invalid_abi_input_rejected=True,
                scope="Real staged shared library and all checkpoint input bytes verified without running CUDA kernels.")


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), sys.argv[2]), indent=2))
