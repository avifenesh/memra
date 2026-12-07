"""Run the complete protocol on the Linux development CPU with its verified AVX2 pair."""

from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile

from run import configure, digest, measure, read, save


def load_arrays(lane, bench):
    import numpy as np

    fields = read(lane/"fields.json")
    original = bench / "q8-c4-physical-cpu/source"
    arrays, shards = {}, {}
    for key,f in fields["fields"].items():
        if f["file"] not in shards:
            shards[f["file"]] = np.memmap(original/f["file"],dtype="u1",mode="r")
        blob = np.ndarray(tuple(f["shape"]),dtype=f["dtype"],buffer=shards[f["file"]],offset=f["offset"])
        assert sha256(memoryview(blob)).hexdigest() == f["sha256"]
        arrays[key] = blob
    return arrays


def main(short, bench):
    host = configure(8)
    assert {"avx2", "avx_vnni"} <= set(host["flags"])
    lane = short / "c4-q8-cpu-shards"
    heldout = short / "sharding/host-schedule"
    sys.path.insert(0,str(heldout))
    arrays = load_arrays(lane,bench)
    previous = bench/"expert-reuse/fold.so"
    current = bench/"cpu-expert-broadcast/fold-biased_sum.so"
    assert digest(previous) == read(short/"sharding/cpu-multirow-panels/cumulative-build.json")["baseline_elf_sha256"]
    assert digest(current) == read(short/"sharding/cpu-expert-broadcast/build.json")["fold-biased_sum"]["elf_sha256"]
    with tempfile.TemporaryDirectory(dir=bench/"q8-c4-physical-cpu") as tmp:
        stage = Path(tmp)
        for base, names in ((lane,("probe.so","fields.json","assignments.json")),
                            (heldout,("heldout-fixture.json","heldout-captures.npz"))):
            for name in names:
                os.symlink((base/name).resolve(),stage/name)
        row = measure(stage,stage,arrays,host,current,previous,"Linux development CPU",
                      lambda data: save(stage/"partial.json",data))
    save(lane/"linux-qualification.json",dict(row,driver_sha256=digest(lane/"run.py")))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
