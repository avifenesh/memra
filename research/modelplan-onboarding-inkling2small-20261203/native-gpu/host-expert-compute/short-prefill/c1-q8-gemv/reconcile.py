"""Collect the solo BF16 projection experiment from its exclusive sponsored GPU job."""

from hashlib import sha256
import fcntl
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    read = lambda path: json.loads(path.read_bytes())

    def digest(path):
        payload = (
            path.read_bytes()
            if path.is_file()
            else gzip.decompress((path.parent / (path.name + ".gz")).read_bytes())
        )
        return sha256(payload).hexdigest()

    fixture = read(HERE / "fixtures.json")
    cpu = read(HERE / "cpu-proof.json")
    build = read(HERE / "build.json")
    native = read(HERE / "native-source.json")
    assert cpu["fixtures_sha256"] == digest(HERE / "fixtures.json") and cpu[
        "reference_sha256"
    ] == digest(HERE / "reference.cpp")
    assert (
        native["commit"]
        == read(HERE.parent / "c1-q8-router/cache-build.json")["native_commit"]
    )
    assert (
        native["extracted_control_sha256"] == build["sources"]["solo_gemv_control.cuh"]
        and native["packing_reader_sha256"]
        == build["sources"]["inkling2_bf16_blocks.cuh"]
    )
    assert (
        all(digest(HERE / n) == v for n, v in build["sources"].items())
        and len(build["resources"]) == 24
    )
    assert all(
        cpu["suites"][suite]["outputs"]
        == 8 * sum(fixture["weights"][n]["receipt"]["shape"][0] for n in matrices)
        for suite, matrices in fixture["suites"].items()
    )
    collector = module("solo_gemv_collect", BASE / "reconcile.py")
    collector.reconcile_lane(
        HERE,
        {
            n: HERE / n
            for n in ("run.py", "fixtures.json", "cpu-proof.json", "build.json")
        },
        "solo-gemv",
        "solo-gemv-error",
    )


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
