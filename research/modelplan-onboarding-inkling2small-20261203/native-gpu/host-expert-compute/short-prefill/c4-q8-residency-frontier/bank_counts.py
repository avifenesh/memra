"""Count banked and deferred weights using the serving engine's native planners."""

import shutil
import subprocess

import numpy as np

from frontier import SHORT, read, sha


def counts(work, routes, prices, slots):
    src = SHORT / "c1-q8-expert-residency/native"
    receipts = read(SHORT / "c4-q8-host-packs/route-fixture-check.json")[
        "source_sha256"
    ]
    local = work / "bank-planner"
    if not local.exists():
        local.mkdir()
        entry = [
            SHORT / "c4-q8-sharding/misses.rs",
            SHORT / "c4-q8-grouped-retained/deferred_masks.rs",
        ]
        for path in (
            *entry,
            src / "decode_slots.rs",
            src / "decode_visits.rs",
            src / "expert_waves.rs",
        ):
            assert sha(path) == receipts[path.name]
            shutil.copyfile(path, local / path.name)
        for path in entry:
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    "--cfg",
                    "decayed",
                    "-A",
                    "dead_code",
                    "-O",
                    path.name,
                    "-o",
                    path.stem,
                ],
                cwd=local,
                check=True,
            )
    routes = np.asarray(routes).reshape(63, 48, 32)
    for name, array in [("routes", routes), ("sizes", prices), ("slots", slots)]:
        np.asarray(array, dtype="<u4").tofile(local / name)
    slab = read(SHORT / "kv-c4-k8v5/kv-serving.json")["arms"]["q8"]["ready"][
        "shared_expert_upload_bytes"
    ]
    subprocess.run(
        ["./misses", "routes", "sizes", "slots", "states"], cwd=local, check=True
    )
    subprocess.run(
        ["./deferred_masks", "routes", "states", "sizes", str(slab), "flags"],
        cwd=local,
        check=True,
    )
    states = np.fromfile(local / "states", np.uint8).reshape(routes.shape)
    flags = np.fromfile(local / "flags", np.uint8).reshape(63, 48, 1)
    offsets = np.arange(48)[:, None] * 384
    result = np.zeros((63, 2), np.int64)
    for col, active in enumerate(
        ((states == 2) & ((flags & 2) != 0), (states == 3) & ((flags & 1) != 0))
    ):
        for step, (ids, mask) in enumerate(zip(routes, active, strict=True)):
            result[step, col] = prices.ravel()[np.unique((ids + offsets)[mask])].sum()
    return result
