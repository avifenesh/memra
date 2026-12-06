"""Identify identical late-decode gather payloads on the two changed files and two unchanged controls."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent


def main(repo, short, bench, method, library, out):
    sys.path.insert(
        0,
        str(
            short
            / "retained-transfer/divergence/native-visits/native-homes/backed-slots"
        ),
    )
    from profile_backing import expert_spans

    api = importlib.util.spec_from_file_location("pinned_gather", method)
    gather = importlib.util.module_from_spec(api)
    api.loader.exec_module(gather)
    kp = bench / "kv-precision"
    sealed = json.loads((kp / "c4-expert-transfers.json").read_bytes())
    ranges = expert_spans(bench)
    fixture = kp / "c4-retention-routes.npz"
    mode = "synchronous"
    with tempfile.TemporaryDirectory() as raw:
        work = Path(raw)
        for name, sha in sealed["production_source_sha256"].items():
            path = repo / "crates/memra-engine/src/inkling2_gpu" / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
            shutil.copyfile(path, work / name)
        shutil.copyfile(HERE / "waves.rs", work / "main.rs")
        subprocess.run(
            ["rustc", "--edition=2024", "-O", work / "main.rs", "-o", work / "waves"],
            check=True,
        )
        with np.load(fixture, allow_pickle=False) as f:
            i = f["names"].tolist().index(mode)
            route = f["rows"][f["indexes"][i]].transpose(0, 2, 1, 3).astype("<u4")
            assert (
                hashlib.sha256(route.tobytes()).hexdigest()
                == sealed["offsets"][mode]["selected_sha256"]
            )
            route.tofile(work / "route")
            f["slots"].tofile(work / "caps")
            cost = f["host_bytes"]
            cost.tofile(work / "cost")
        subprocess.run(
            [
                work / "waves",
                work / "route",
                work / "caps",
                work / "cost",
                str(sealed["bank_capacity"]),
                work / "out",
            ],
            check=True,
        )
        full = late = 0
        groups = {f"model-{n:05d}.safetensors": [] for n in (2, 3, 26, 23)}
        late_bank = 0
        eligible = 0
        for line in (work / "out").read_text().splitlines():
            kind, step, l, *rest = line.split()
            step = int(step)
            l = int(l)
            if kind == "F":
                value = int(rest[0])
            else:
                ids = list(map(int, rest))
                value = sum(int(cost[l, e]) for e in ids)
                if step >= 33:
                    blocks = [list(r) for e in ids for r in ranges[l, e]]
                    assert sum(hi - lo for _, lo, hi in blocks) == value
                    late_bank += value
                    eligible += 1
                    files = {r[0] for r in blocks}
                    if len(files) == 1:
                        name = next(iter(files))
                        if name in groups:
                            groups[name].append(
                                dict(layer=l, experts=ids, ranges=blocks, step=step)
                            )
            full += value
            late += value if step >= 33 else 0
    reference = sealed["arms"]["77"]["cases"][mode]
    assert (full, late, late_bank) == (
        reference["decode_bytes"],
        reference["late_bytes"],
        reference["late_bytes"] - reference["late_retained_bytes"],
    )
    import os

    cpus = sorted(os.sched_getaffinity(0))[:8]
    assert len(cpus) == 8
    results = {}
    root = bench / "combined-memory-backup/mel-full-source"
    for name, options in groups.items():
        assert len(options) >= 3, (name, len(options))
        chosen = [options[(2 * i + 1) * len(options) // 6] for i in range(3)]
        measured = gather.measure(library.resolve(), root, chosen, cpus)
        assert all(
            row["ranges"] == pick["ranges"]
            for row, pick in zip(measured["sample"], chosen, strict=True)
        )
        results[name] = dict(
            total_single_file_waves=len(options),
            steps=[s["step"] for s in chosen],
            **measured,
        )
    result = dict(
        checkpoint=sealed["checkpoint"],
        policy_sha256=sealed["arms"]["77"]["policy_sha256"],
        concurrency=4,
        cohort=sealed["cohort"],
        route_window=mode,
        route_sha256=sealed["offsets"][mode]["selected_sha256"],
        bank_capacity=sealed["bank_capacity"],
        late_grants=30,
        late_staging_waves=eligible,
        late_bank_bytes=late_bank,
        late_total_expert_bytes=late,
        source_sha256=sealed["production_source_sha256"],
        method_sha256=hashlib.sha256(method.read_bytes()).hexdigest(),
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        by_file=results,
        scope="Systematic three solo-file staging waves per backing stratum from the native 77-donor C4 replay on archived Q8 routes. Linux CPU measurements use original warmed checkpoint files. Sponsored probes use identical payload hashes on the loaded K8/V5 model.",
    )
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "late staging",
        eligible,
        late_bank,
        [
            (k, v["total_single_file_waves"], v["sample_bytes"])
            for k, v in results.items()
        ],
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
