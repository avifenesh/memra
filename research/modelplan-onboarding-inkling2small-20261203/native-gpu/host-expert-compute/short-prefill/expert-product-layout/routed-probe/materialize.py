"""Assemble route-ordered expert banks and independently digest their two lossless layouts."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from qualify_overlay import fetch_range, write_at


def materialize(plan_path, directory):
    plan = json.loads(plan_path.read_bytes())
    directory.mkdir(exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        sources = Path(tmp)

        def fetch(item):
            file, obj = item
            assert Path(file).name == file and file.endswith(".safetensors")
            with (sources / file).open("xb") as dest:
                for span in obj["ranges"]:
                    lo, hi = span["lo"], span["hi"]
                    data = fetch_range(
                        plan["checkpoint"], file, obj["bytes"], lo, hi, span["sha256"]
                    )
                    for a, b in span["parts"]:
                        assert lo <= a < b <= hi
                        write_at(dest.fileno(), a, memoryview(data)[a - lo : b - lo])
                os.fsync(dest.fileno())

        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(fetch, plan["objects"].items()))
        for case in plan["cases"]:
            name = f"layer{case['layer']}-position{case['position']}"
            path = directory / (name + ".bin")
            route = directory / (name + ".route")
            assert [case["expert_ids"][i] for i in case["descriptors"]] == case[
                "route_ids"
            ]
            route.write_text(" ".join(str(i) for i in case["descriptors"]) + "\n")
            total = sha256()
            by_role = {}
            with path.open("wb") as bank:
                for field in case["fields"]:
                    with (sources / field["file"]).open("rb") as source:
                        data = os.pread(
                            source.fileno(), field["hi"] - field["lo"], field["lo"]
                        )
                    assert len(data) == field["hi"] - field["lo"]
                    total.update(data)
                    bank.write(data)
                    if field["field"] == "trellis":
                        k, n = (2304, 4608) if field["role"] == "w2" else (4608, 2304)
                        matrix = np.frombuffer(data, dtype="<u4").reshape(
                            k // 16, n // 16, 8 * case["bits"]
                        )
                        for group in (1, 8):
                            tiles = matrix.reshape(
                                k // 16, n // (16 * group), group, 8 * case["bits"]
                            )
                            transformed = np.ascontiguousarray(
                                tiles.transpose(1, 0, 2, 3)
                            )
                            assert np.array_equal(
                                transformed.transpose(1, 0, 2, 3), tiles
                            )
                            by_role[field["role"], group, field["expert"]] = dict(
                                bytes=len(data), sha256=sha256(transformed).hexdigest()
                            )
            checks = [
                by_role[part, group, expert]
                for part in ("w1", "w3", "w2")
                for group in (1, 8)
                for expert in case["expert_ids"]
            ]
            result[name] = dict(
                bits=case["bits"],
                width=len(case["descriptors"]),
                experts=len(case["expert_ids"]),
                bank_sha256=total.hexdigest(),
                route_sha256=sha256(route.read_bytes()).hexdigest(),
                bytes=path.stat().st_size,
                transformed=checks,
            )
    return dict(
        checkpoint=plan["checkpoint"],
        plan_sha256=sha256(plan_path.read_bytes()).hexdigest(),
        source_payload_bytes=plan["source_payload_bytes"],
        signed_wire_bytes=plan["signed_wire_bytes"],
        cases=result,
    )


if __name__ == "__main__":
    path, folder, output = map(Path, sys.argv[1:])
    report = materialize(path, folder)
    pending = output.with_suffix(".pending")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(output)
    print(
        "Verified",
        sum(len(v["transformed"]) for v in report["cases"].values()),
        "packed matrices",
    )
