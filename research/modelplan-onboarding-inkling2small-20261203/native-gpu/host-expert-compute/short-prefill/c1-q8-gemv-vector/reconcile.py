"""Run the compiled vector layout against stock and scalar-transposed GPU controls."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    read = lambda p: json.loads(p.read_bytes())
    digest = lambda p: sha256(p.read_bytes()).hexdigest()
    base = SHORT / "c1-q8-gemv"
    parent = read(base / "job.json")
    launcher = module("vector_wrapper", HERE / "run.py")
    assert launcher.PARENT == parent["package_sha256"] == digest(base / "files.json")
    build = read(HERE / "build.json")
    plan = read(HERE / "composition.json")
    layout = read(HERE / "layout-check.json")
    assert (
        plan["parent_binary_sha256"] == read(base / "build.json")["binary_sha256"]
        and plan["files"] == build["sources"]
    )
    assert build["sources"]["vector_input.cuh"] == digest(
        HERE / "vector_input.cuh"
    ) and build["sources"]["vector_probe.cu"] == digest(HERE / "vector_probe.cu")
    assert len(build["vector_instructions"]) == 6 and all(
        v["LDS.128"] and v["STS.128"] for v in build["vector_instructions"].values()
    )
    assert [s["old_max_words_per_bank_per_128B_group"] for s in layout["cases"]] == [
        4,
        4,
    ] and all(
        s["new_max_words_per_bank_per_128B_group"]
        == s["new_scatter_max_words_per_bank_per_128B_group"]
        == 1
        for s in layout["cases"]
    )
    assets = {
        "run.py": HERE / "run.py",
        "build.json": HERE / "build.json",
        "fixtures.json": base / "fixtures.json",
        "cpu-proof.json": base / "cpu-proof.json",
    }
    collector = module("vector_collector", BASE / "reconcile.py")
    collector.reconcile_lane(HERE, assets, "solo-gemv", "solo-gemv-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
