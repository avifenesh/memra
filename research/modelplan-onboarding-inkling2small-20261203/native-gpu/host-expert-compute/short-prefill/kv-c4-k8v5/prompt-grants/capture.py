"""Capture the real Layby prompt scheduler's spans and the frozen router decisions."""

import argparse
import asyncio
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


async def schedule(scheduler, lengths, width, mode):
    native = scheduler.PrefillNative(
        None,
        None,
        width,
        width,
        True,
        fill_workspace=True,
        whole_prompts=mode == "whole",
        first_response=mode == "first",
    )
    grants = []

    def step(spans):
        grants.append([[slot, start, len(tokens)] for slot, start, tokens, _ in spans])
        emit = [slot for slot, _, _, last in spans if last]
        return dict(
            emitted_sessions=emit,
            tokens=emit,
            counters={},
            rows=[len(tokens) for _, _, tokens, _ in spans],
        )

    native.step_prompts = step
    outputs = await asyncio.gather(
        *(
            native.advance(i, list(range(length)), 0, True, False)
            for i, length in enumerate(lengths)
        )
    )
    assert [out[0] for out in outputs] == [[i] for i in range(len(lengths))]
    return grants


def capture(short, bench, c4, placement, output):
    sys.path[:0] = [
        str(short / name)
        for name in (
            "layer-prefill",
            "joint-decode",
            "joint-decode/package",
        )
    ]
    import prefill_scheduler
    from traffic import trajectories

    assert (
        Path(prefill_scheduler.__file__).resolve()
        == (short / "layer-prefill/prefill_scheduler.py").resolve()
    )

    read = lambda p: json.loads(p.read_bytes())
    spec = read(short / "descriptors/input.json")
    reference = read(c4 / "c4-expert-transfers.json")
    protocol = read(c4 / "armed.json")
    sponsor = read(output / "c8-affinity.json")
    assert (
        sponsor["phase"] == "complete"
        and sponsor["checkpoint"] == reference["checkpoint"]
    )
    case_names = [s["case"] for s in spec["members"]]
    indices = [case_names.index(n) for n in protocol["cases"]]
    prompts, _ = trajectories(bench / "combined-memory-backup/q8-256k", spec)
    assert (
        sha(np.concatenate([prompts[i] for i in indices]).astype("<u4").tobytes())
        == reference["prompt_sha256"]
    )
    lengths = [len(prompts[i]) for i in indices]
    assert sum(lengths) == protocol["prompt_tokens"] == 795 and len(lengths) == 4
    with np.load(c4 / "c4-retention-routes.npz", allow_pickle=False) as frozen:
        cost4 = frozen["host_bytes"]
    assert all(len(np.unique(layer[layer > 0])) == 1 for layer in cost4)
    cost8 = np.repeat(cost4.max(axis=1)[:, None], cost4.shape[1], axis=1)
    for layer, resident in enumerate(read(placement)["device_resident_ids"]):
        cost8[layer, resident] = 0

    async def collect():
        rows = []
        for width in range((sum(lengths) + 1) // 2, sum(lengths) + 1):
            for mode in ("fair", "whole", "first"):
                grants = await schedule(prefill_scheduler, lengths, width, mode)
                assert len(grants) in (1, 2)
                rows.append(dict(width=width, mode=mode, grants=grants))
        rows.append(
            dict(
                width=protocol["workspace_rows"],
                mode="fair",
                grants=await schedule(
                    prefill_scheduler, lengths, protocol["workspace_rows"], "fair"
                ),
            )
        )
        return rows

    stored = dict(
        checkpoint=reference["checkpoint"],
        cases=case_names,
        c4_slots=indices,
        lengths=[len(p) for p in prompts],
        source_sha256={
            "prefill_scheduler.py": sha(Path(prefill_scheduler.__file__).read_bytes()),
            "c8_placement": sha(placement.read_bytes()),
            "expert_waves.rs": reference["production_source_sha256"]["expert_waves.rs"],
            "c8_affinity": sha((output / "c8-affinity.json").read_bytes()),
        },
        prompt_sha256=reference["prompt_sha256"],
        stage=reference["bank_capacity"],
        c4_joint_bytes=reference["arms"]["77"]["prompt_bytes"],
        schedules=asyncio.run(collect()),
    )
    for name, rows in (
        ("prompt-routes.txt", np.concatenate(prompts).reshape(-1, 48 * 8)),
        ("host-bytes-77.txt", cost4),
        ("host-bytes-333.txt", cost8),
    ):
        np.savetxt(output / name, rows, fmt="%u")
        stored["source_sha256"][name] = sha((output / name).read_bytes())
    with (output / "schedules.json.gz").open("wb") as file:
        with gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as packed:
            packed.write(json.dumps(stored, separators=(",", ":")).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("short", "bench", "c4", "placement", "output"):
        parser.add_argument(name, type=Path)
    capture(**vars(parser.parse_args()))
