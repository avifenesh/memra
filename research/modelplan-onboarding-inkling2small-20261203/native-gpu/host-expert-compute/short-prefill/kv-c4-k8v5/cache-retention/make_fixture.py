"""Freeze the same 33 C4 route windows and 77-donor placement used in the native transfer replay."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


def make(short, bench, previous, output):
    record = json.loads(previous.read_bytes())
    visits = short / "retained-transfer/divergence/native-visits"
    sys.path.insert(0, str(visits / "native-homes/backed-slots"))
    from profile_backing import expert_spans, heldout_wires, read, set_policy

    all_names = [
        item["case"] for item in read(short / "descriptors/input.json")["members"]
    ]
    selected = [all_names.index(name) for name in record["cohort"]]
    ranges = expert_spans(bench)
    sizes = np.array(
        [
            [sum(hi - lo for _, lo, hi in ranges[l, e]) for e in range(384)]
            for l in range(48)
        ],
        dtype="<u4",
    )
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        qualified = set_policy(visits / "host-budget-layout-90", sizes, work)
        assert qualified["policy_sha256"] == record["arms"]["77"]["policy_sha256"]
        host = np.fromfile(work / "layout", "<u4").reshape(48, 384)
        assert all(len(np.unique(layer[layer != 0])) <= 1 for layer in host)
        capacity = np.fromfile(work / "caps", "<u4")
        assert int(capacity.sum()) == 426
        names = list(record["arms"]["77"]["cases"])
        assert len(names) == 33
        wires, _ = heldout_wires(bench, work)
        # Store each user's per-grant routing decisions once, even where windows overlap.
        unique, keys, indexes = [], {}, []
        for name in names:
            path, source = wires[name]
            routes = np.take(source[:63], selected, axis=2).astype("<u4")
            assert routes.shape == (63, 48, 4, 8) and routes.max() < 384
            assert (
                hashlib.sha256(routes.tobytes()).hexdigest()
                == record["offsets"][name]["selected_sha256"]
            )
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == record["offsets"][name]["parent_sha256"]
            )
            refs = []
            for step in routes.transpose(0, 2, 1, 3):
                ids = []
                for row in step:
                    key = row.astype("<u2").tobytes()
                    if key not in keys:
                        keys[key] = len(unique)
                        unique.append(row.astype("<u2"))
                    ids.append(keys[key])
                refs.append(ids)
            indexes.append(refs)
        np.savez_compressed(
            output,
            names=np.array(names),
            indexes=np.array(indexes, dtype="<u4"),
            rows=np.array(unique, dtype="<u2"),
            host_bytes=host,
            slots=capacity,
        )
    print(
        len(names),
        "windows;",
        len(unique),
        "distinct per-session route rows;",
        output.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["short", "bench", "previous", "output"]:
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    make(**vars(args))
