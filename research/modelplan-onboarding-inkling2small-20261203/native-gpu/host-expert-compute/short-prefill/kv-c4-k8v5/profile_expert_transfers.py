"""Price C4 expert sharding and deferred uploads using archived routes and Memra's native planner."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def sha(value):
    return hashlib.sha256(value).hexdigest()


def replay(short, repo, bench, protocol_file, output):
    visits = short / "retained-transfer/divergence/native-visits"
    slots = visits / "native-homes/backed-slots"
    overlap = slots.parent / "retained-overlap"
    sys.path.insert(0, str(slots))
    from profile_backing import expert_spans, heldout_wires, read, set_policy

    sys.path.insert(0, str(visits.parent))
    from device_grants import build_waves
    from mixed_registration import wave_ids

    protocol = read(protocol_file)
    spec = read(short / "descriptors/input.json")
    names = [m["case"] for m in spec["members"]]
    indices = [names.index(name) for name in protocol["cases"]]
    assert len(set(indices)) == protocol["concurrency"] == 4
    ranges = expert_spans(bench)
    sizes = np.asarray([[sum(b - a for _, a, b in ranges[l, e]) for e in range(384)] for l in range(48)], dtype="<u4")
    historical = read(slots / "decode-fill-price.json")
    bank = read(slots / "control-ready.json")["ready"]["shared_expert_upload_bytes"]
    native = repo / "crates/memra-engine/src/inkling2_gpu"
    parents, arms, source = {}, {}, {}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for name in ("decode_slots.rs", "decode_visits.rs", "expert_waves.rs"):
            shutil.copyfile(native / name, work / name)
            source[name] = sha((work / name).read_bytes())
        shutil.copyfile(overlap / "replay.rs", work / "main.rs")
        subprocess.run(["rustc", "--edition=2024", "-O", work / "main.rs", "-o", work / "decode"], check=True)
        assert build_waves(repo, work) == source["expert_waves.rs"]
        wires, _ = heldout_wires(bench, work)
        from traffic import trajectories

        prompts, _ = trajectories(bench / "combined-memory-backup/q8-256k", spec)
        prompt = np.concatenate([prompts[i] for i in indices])
        assert prompt.shape == (protocol["prompt_tokens"], 48, 8)
        # The historical native replay uses eight columns and ignores sentinel sessions.
        # Remap the four selected sessions to the active C4 slot numbering.
        distinct, seen = {}, {}
        for name, (path, original) in wires.items():
            if name in historical["layouts"]["77"]["cases"]:
                assert sha(path.read_bytes()) == historical["layouts"]["77"]["cases"][name]["route_sha256"]
            selected = np.take(original[:63], indices, axis=2)
            assert selected.shape == (63, 48, 4, 8) and selected.max() < 384
            identity = sha(selected.tobytes())
            parents[name] = dict(selected_sha256=identity, parent_sha256=sha(path.read_bytes()))
            if identity in seen:
                continue
            seen[identity] = name
            projected = np.full((63, 48, 8, 8), 2**32 - 1, dtype="<u4")
            projected[:, :, :4, :] = selected
            projected.tofile(work / ("c4-" + name))
            distinct[name] = work / ("c4-" + name)

        for placement in (visits / "host-budget-layout-90", slots):
            qualification = set_policy(placement, sizes, work)
            key = str(qualification["donor_slots"])
            assert qualification["policy_sha256"] == historical["layouts"][key]["policy_sha256"]
            costs = np.fromfile(work / "layout", "<u4").reshape(48, 384)
            prompt_bytes = 0
            for layer in range(48):
                waves = wave_ids(work, prompt[:, layer].ravel(), costs[layer], [], spec["stage"])
                prompt_bytes += sum(int(costs[layer, expert]) for wave in waves for expert in wave)
            cases = {}
            for name, path in distinct.items():
                subprocess.run([work / "decode", path, work / "caps", work / "layout", str(bank), work / "rows"], check=True)
                rows = np.fromfile(work / "rows", "<u8").reshape(63, 48, 9)
                assert np.all(rows[:, :, 0] == np.arange(63)[:, None]) and np.all(rows[:, :, 2] == 4)
                assert np.all(rows[:, :, 1] == np.arange(48)[None, :])
                late = rows[33:63]
                cases[name] = dict(decode_bytes=int(rows[:, :, 4:6].sum()),
                                   late_bytes=int(late[:, :, 4:6].sum()),
                                   late_retained_bytes=int(late[:, :, 4].sum()),
                                   late_defer_eligible_bytes=int((late[:, :, 4] * late[:, :, 6]).sum()),
                                   late_defer_eligible_layers=int(late[:, :, 6].sum()))
            arms[key] = dict(policy_sha256=qualification["policy_sha256"], prompt_bytes=prompt_bytes, cases=cases)

    controls, alternative = arms["77"], arms["333"]
    pairs = {}
    for name, base in controls["cases"].items():
        trial = alternative["cases"][name]
        pairs[name] = dict(late_upload_reduction=1 - trial["late_bytes"] / base["late_bytes"],
                           burst_bytes_saved=controls["prompt_bytes"] + base["decode_bytes"]
                           - alternative["prompt_bytes"] - trial["decode_bytes"])
    result = dict(checkpoint=historical["checkpoint"], protocol_sha256=sha(protocol_file.read_bytes()),
                  cohort=protocol["cases"], capture_sha256={names[i]: spec["members"][i]["trajectory_sha256"] for i in indices},
                  bank_capacity=bank, production_source_sha256=source, prompt_sha256=sha(prompt.tobytes()),
                  offsets=parents, distinct_route_windows=len(pairs), arms=arms, pairs=pairs,
                  scope="CPU replay of archived Q8 routes for the four selected prompts. One 795-token prompt grant and 63 four-user decode grants. Late metrics cover the final 30 grants. Offset windows overlap. K8/V5 routing and GPU serving time require live measurements.")
    temp = output.with_suffix(".pending")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(output)


if __name__ == "__main__":
    replay(*map(Path, sys.argv[1:]))
