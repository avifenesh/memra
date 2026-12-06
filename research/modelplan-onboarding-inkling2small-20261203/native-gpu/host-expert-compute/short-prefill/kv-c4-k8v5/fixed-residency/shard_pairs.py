"""Fit the choice of two file-backed shards on calibration-only four-user workloads."""

import argparse
from itertools import combinations
from pathlib import Path
import sys
import tempfile

import numpy as np

from study import (
    by_file,
    compile_replay,
    file_bytes,
    read,
    reductions,
    replay,
    save,
    sha,
)


def select(training, backing, output):
    corpus = read(training)
    placement = read(backing / "control/placement.json")
    files = corpus["files"]
    physical = {r["file"]: r for r in placement["shards"]}
    assert set(files) == set(physical) and len(files) == 29
    reference = read(backing / "control/file-home-check.json")[
        "full_model_expected_tmpfs_bytes"
    ]
    total_pages = placement["retained_tmpfs_pages"]
    prompt = np.asarray(corpus["prompt"], dtype=np.int64)
    full = np.asarray(corpus["decode"], dtype=np.int64)
    late = np.asarray(corpus["late"], dtype=np.int64)
    assert prompt.shape == (70, 29) and full.shape == late.shape == (140, 29)
    scores = []
    for a, b in combinations(range(len(files)), 2):
        pair = [files[a], files[b]]
        amounts = {
            phase: total - sum(physical[n][phase + "_tmpfs_page_bytes"] for n in pair)
            for phase, total in total_pages.items()
        }
        t = prompt[:, [a, b]].sum(axis=1)
        d = full[:, [a, b]].sum(axis=1)
        end = late[:, [a, b]].sum(axis=1)
        scores.append(
            dict(
                files=pair,
                ram_bytes=amounts,
                comparable_peak=max(amounts.values()) <= max(reference.values()),
                mean_prompt_GB=float(t.mean() / 1e9),
                mean_decode_GB=float(d.mean() / 1e9),
                mean_late_GB=float(end.mean() / 1e9),
                objective_bytes=int((np.repeat(t, 2) + d).sum()),
            )
        )
    eligible = [s for s in scores if s["comparable_peak"]]
    ordered = sorted(eligible, key=lambda s: (s["objective_bytes"], s["files"]))
    save(
        output,
        dict(
            checkpoint=corpus["checkpoint"],
            policy_sha256=corpus["policy_sha256"],
            training_sha256=sha(training),
            fixed_experts=sum(map(len, placement["device_resident_ids"])),
            peak_comparison_bytes=max(reference.values()),
            total_pairs=len(scores),
            eligible=len(eligible),
            selected=ordered[0],
            runners_up=ordered[1:6],
            controls=[
                s
                for s in scores
                if s["files"]
                in [
                    placement["required_file_backing"],
                    read(backing / "candidate/placement.json")["required_file_backing"],
                ]
            ],
            scope="Minimize file-backed expert bytes over one prompt and 63 decode grants on the training cohorts. For the comparison, peak RAM-backed preload pages must fit within the observed control footprint. No changes to GPU residence, checkpoint bytes, or the number of file-backed shards.",
        ),
    )


def evaluate(repo, short, bench, c4, fixture, selected, output):
    plan = read(selected)
    ref = read(c4 / "c4-expert-transfers.json")
    exposure = read(c4 / "c4-shard-exposure.json")
    assert (
        plan["policy_sha256"] == exposure["policy_sha256"]
        and plan["checkpoint"] == ref["checkpoint"]
    )
    sys.path.insert(0, str(short / "retained-transfer/elastic"))
    from io_probe import index

    header = read(short / "decode-transfer/live-header-layout.json")
    spans = index(
        bench / "combined-memory-backup/mel-full-source",
        header,
        {(l, e) for l in range(48) for e in range(384)},
    )
    with np.load(fixture, allow_pickle=False) as f:
        names = f["names"].tolist()
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4)
        layout, slots = f["host_bytes"], f["slots"]
    files, weights = file_bytes(spans, layout, header["headers_sha256"])
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        compile_replay(repo, ref, work)
        counts, transfers = replay(work, routes, layout, slots)
        late_counts = np.fromfile(work / "late", dtype="u1").reshape(counts.shape)
        full, late = by_file(counts, weights), by_file(late_counts, weights)
    assert np.array_equal(full.sum(axis=1), transfers[:, :, 0].sum(axis=1))
    assert np.array_equal(late.sum(axis=1), transfers[:, 33:, 0].sum(axis=1))
    archived_files = [files.index(n) for n in exposure["source_files"]]
    assert all(
        late[i, archived_files].tolist() == exposure["cases"][name]["bytes_by_file"]
        for i, name in enumerate(names)
    )
    import gzip
    import json

    grants = c4 / "prompt-grants"
    spec = json.loads(gzip.decompress((grants / "schedules.json.gz").read_bytes()))
    assert (
        sha(grants / "prompt-routes.txt") == spec["source_sha256"]["prompt-routes.txt"]
    )
    p = np.split(
        np.loadtxt(grants / "prompt-routes.txt", dtype="<u2").reshape(-1, 48, 8),
        np.cumsum(spec["lengths"])[:-1],
    )
    q = np.concatenate([p[i] for i in spec["c4_slots"]])
    seen = np.zeros((1, 48, 384), dtype=np.uint8)
    for layer in range(48):
        seen[0, layer, q[:, layer].ravel()] = 1
    prompt = by_file(seen, weights)[0]
    assert int(prompt.sum()) == ref["arms"]["77"]["prompt_bytes"]
    arms = {}
    for key, pair in (
        ("control", exposure["control_pair"]),
        ("armed", exposure["candidate_pair"]),
        ("fitted", plan["selected"]["files"]),
    ):
        ids = [files.index(n) for n in pair]
        arms[key] = dict(
            files=pair,
            prompt_bytes=int(prompt[ids].sum()),
            full=full[:, ids].sum(axis=1).tolist(),
            late=late[:, ids].sum(axis=1).tolist(),
        )
    comparisons = {}
    for key in ("control", "armed"):
        comparisons[key] = {
            m: reductions(np.array(arms[key][m]), np.array(arms["fitted"][m]))
            for m in ("full", "late")
        }
        comparisons[key]["prompt_bytes_saved"] = (
            arms[key]["prompt_bytes"] - arms["fitted"]["prompt_bytes"]
        )
    save(
        output,
        dict(
            checkpoint=plan["checkpoint"],
            selection_sha256=sha(selected),
            fixture_sha256=sha(fixture),
            windows=names,
            arms=arms,
            comparisons=comparisons,
            scope="Bytes addressed in file-backed shards on frozen Q8 routes, with unchanged native upload work. These are not physical disk-read bytes or measured RTX speedups.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for name, fields in (
        ("select", ("training", "backing", "output")),
        ("evaluate", ("repo", "short", "bench", "c4", "fixture", "selected", "output")),
    ):
        sub = subs.add_parser(name)
        for field in fields:
            sub.add_argument(field, type=Path)
    args = vars(parser.parse_args())
    op = args.pop("mode")
    (select if op == "select" else evaluate)(**args)
