"""Verify unchanged native cache admissions and bank geometry on the 77-slot decode routes."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SLOTS = HERE.parent / "backed-slots"
sys.path.insert(0, str(SLOTS))
from profile_backing import (
    NATIVE,
    digest,
    expert_spans,
    heldout_wires,
    read,
    save,
    set_policy,
)


def qualify(repo, bench, output):
    proof = read(SLOTS / "decode-fill-price.json")
    bank = read(SLOTS / "control-ready.json")["ready"]["shared_expert_upload_bytes"]
    spans = expert_spans(bench)
    sizes = np.asarray(
        [
            [sum(b - a for _, a, b in spans[layer, expert]) for expert in range(384)]
            for layer in range(48)
        ],
        dtype="<u4",
    )
    src = repo / "crates/memra-engine/src/inkling2_gpu"
    cases = {}
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        modules = {}
        for name in ("decode_slots.rs", "decode_visits.rs", "expert_waves.rs"):
            shutil.copy(src / name, work / name)
            modules[name] = digest((work / name).read_bytes())
        shutil.copy(HERE / "replay.rs", work / "main.rs")
        subprocess.run(
            ["rustc", "--edition=2024", "-O", work / "main.rs", "-o", work / "replay"],
            check=True,
        )
        wires, capture = heldout_wires(bench, work)
        qualification = set_policy(NATIVE / "host-budget-layout-90", sizes, work)
        baseline = proof["layouts"]["77"]
        assert (
            capture == proof["capture"]
            and qualification["policy_sha256"] == baseline["policy_sha256"]
        )
        for name, previous in baseline["cases"].items():
            wire = wires[name][0]
            assert digest(wire.read_bytes()) == previous["route_sha256"]
            subprocess.run(
                [
                    work / "replay",
                    wire,
                    work / "caps",
                    work / "layout",
                    str(bank),
                    work / "rows",
                ],
                check=True,
            )
            rows = np.fromfile(work / "rows", "<u8").reshape(-1, 9)
            steps = []
            for old in previous["steps"]:
                selected = rows[rows[:, 0] == old["step"]]
                assert selected.shape == (48, 9) and np.all(selected[:, 2] == 8)
                assert int(selected[:, 4].sum()) == old["retained_bytes"]
                assert int(selected[:, 4:6].sum()) == old["all_miss_bytes"]
                moved = selected[selected[:, 6] == 1]
                steps.append(
                    dict(
                        step=old["step"],
                        eligible_layers=len(moved),
                        ready_ranks=int(moved[:, 7].sum()),
                        deferred_bytes=int(moved[:, 4].sum()),
                        retained_bytes=old["retained_bytes"],
                        bank_bytes=int(selected[:, 5].sum()),
                        total_waves=int(selected[:, 8].sum()),
                    )
                )
            cases[name] = dict(
                route_sha256=previous["route_sha256"],
                steps=steps,
                verified_layer_grants=len(rows),
                late_layer_grants=48 * len(steps),
            )
    save(
        output,
        dict(
            checkpoint=proof["checkpoint"],
            policy_sha256=baseline["policy_sha256"],
            bank_capacity=bank,
            native_sha256=modules,
            cases=cases,
            scope="Native visit ranking and production bank planner on archived 77-slot trajectories. Every routed rank, upload ID, bank offset and wave count checked. Deferral opportunity is measured in bytes and ready ranks; wall time requires a GPU serving run.",
        ),
    )


if __name__ == "__main__":
    qualify(*map(Path, sys.argv[1:]))
