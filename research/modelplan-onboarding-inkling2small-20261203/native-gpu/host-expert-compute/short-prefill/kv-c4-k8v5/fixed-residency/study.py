"""Fit lossless four-user expert placement on separate calibration prompts and replay the frozen candidate."""

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def compile_replay(repo, ref, work):
    for name in ("decode_slots.rs", "decode_visits.rs"):
        source = repo / "crates/memra-engine/src/inkling2_gpu" / name
        assert sha(source) == ref["production_source_sha256"][name]
        shutil.copyfile(source, work / name)
    shutil.copyfile(HERE / "replay.rs", work / "main.rs")
    subprocess.run(
        ["rustc", "--edition=2024", "-O", work / "main.rs", "-o", work / "replay"],
        check=True,
    )


def replay(work, routes, costs, slots):
    assert routes.shape[1:] == (63, 48, 4, 8) and routes.max() < 384
    routes.astype("<u4").tofile(work / "routes")
    costs.astype("<u4").tofile(work / "sizes")
    slots.astype("<u4").tofile(work / "slots")
    subprocess.run(
        [
            work / "replay",
            *(
                work / n
                for n in ("routes", "sizes", "slots", "counts", "costs", "late")
            ),
        ],
        check=True,
    )
    counts = np.fromfile(work / "counts", dtype="u1").reshape(len(routes), 48, 384)
    transfers = np.fromfile(work / "costs", dtype="<u8").reshape(len(routes), 63, 2)
    assert np.array_equal(
        (counts * costs).sum(axis=(1, 2)), transfers[:, :, 0].sum(axis=1)
    )
    return counts, transfers


def file_bytes(spans, layout, checkpoint_files):
    files = sorted(checkpoint_files)
    weights = np.zeros((len(files), *layout.shape), dtype="<u4")
    indices = {name: i for i, name in enumerate(files)}
    for (layer, expert), runs in spans.items():
        if layout[layer, expert]:
            for name, lo, hi in runs:
                weights[indices[name], layer, expert] += hi - lo
    assert np.array_equal(weights.sum(axis=0), layout)
    return files, weights


def by_file(counts, weights):
    return np.stack(
        [(counts * w).sum(axis=(1, 2), dtype=np.uint64) for w in weights], axis=1
    )


def grant_counts(routes, grant_policy, width):
    counts = np.zeros((48, 384), dtype=np.uint16)
    pos = [0] * len(routes)
    pending = list(range(len(routes)))
    while pending:
        left = [len(routes[i]) - pos[i] for i in pending]
        grant = grant_policy(left, width, width, True)
        parts = []
        for i, n in zip(pending, grant, strict=True):
            parts.append(routes[i][pos[i] : pos[i] + n])
            pos[i] += n
        group = np.concatenate(parts)
        reached = np.zeros_like(counts, dtype=bool)
        for layer in range(48):
            reached[layer, group[:, layer].ravel()] = True
        counts += reached
        pending = [i for i in pending if pos[i] < len(routes[i])]
    return counts


def choose(layout, classes, misses, prompt):
    moves = []
    average = misses.sum(axis=0, dtype=np.int64) + 2 * prompt.sum(
        axis=0, dtype=np.int64
    )
    for layer, groups in enumerate(classes):
        for experts in groups.values():
            add = np.array([e for e in experts if layout[layer, e] > 0], dtype=int)
            drop = np.array([e for e in experts if layout[layer, e] == 0], dtype=int)
            if not len(add) or not len(drop):
                continue
            gain = average[layer, add, None] - average[layer, drop][None, :]
            allowed = gain > 0
            for samples in (misses, prompt):
                for cohort in samples[:, layer]:
                    allowed &= cohort[add, None] >= cohort[drop][None, :]
            a, b = np.nonzero(allowed)
            used_add, used_drop = set(), set()
            for j in np.lexsort((drop[b], add[a], -gain[a, b])):
                incoming, outgoing = int(add[a[j]]), int(drop[b[j]])
                if incoming in used_add or outgoing in used_drop:
                    continue
                used_add.add(incoming)
                used_drop.add(outgoing)
                moves.append([layer, incoming, outgoing])
    return moves


def choose_mean(layout, classes, misses, prompt):
    credit = misses.sum(axis=0, dtype=np.int64) + 2 * prompt.sum(axis=0, dtype=np.int64)
    moves = []
    for layer, groups in enumerate(classes):
        for experts in groups.values():
            host = sorted((e for e in experts if layout[layer, e]), key=lambda e: (-credit[layer, e], e))
            device = sorted((e for e in experts if not layout[layer, e]), key=lambda e: (credit[layer, e], e))
            for incoming, outgoing in zip(host, device):
                if credit[layer, incoming] <= credit[layer, outgoing]:
                    break
                moves.append([layer, incoming, outgoing])
    return moves


def apply(layout, moves):
    candidate = layout.copy()
    for layer, incoming, outgoing in moves:
        size = candidate[layer, incoming]
        assert size > 0 and candidate[layer, outgoing] == 0
        candidate[layer, incoming], candidate[layer, outgoing] = 0, size
    assert np.array_equal(np.sort(candidate, axis=1), np.sort(layout, axis=1))
    return candidate


def reductions(before, after):
    assert before.shape == after.shape and np.all(before > 0)
    change = 1 - after.astype("f8") / before
    return dict(
        lower=int((after < before).sum()),
        equal=int((after == before).sum()),
        higher=int((after > before).sum()),
        minimum=float(change.min()),
        median=float(np.median(change)),
        maximum=float(change.max()),
    )


def prices(base, trial, prompts, alt_prompts):
    return dict(
        prompt=reductions(prompts, alt_prompts),
        decode=reductions(base[:, :, 0].sum(axis=1), trial[:, :, 0].sum(axis=1)),
        late=reductions(base[:, 33:, 0].sum(axis=1), trial[:, 33:, 0].sum(axis=1)),
        total=reductions(
            prompts + base[:, :, 0].sum(axis=1),
            alt_prompts + trial[:, :, 0].sum(axis=1),
        ),
    )


def fit(repo, c4, fixture, short, bench, output, file_profile=None, mean_credit=False):
    ref = read(c4 / "c4-expert-transfers.json")
    spec = read(c4 / "armed.json")
    registry = read(short / "retained-transfer/divergence/residency-fit.json")[
        "training"
    ]
    sys.path[:0] = [
        str(short / d)
        for d in ("layer-prefill", "joint-decode/package", "retained-transfer/elastic")
    ]
    from prefill_scheduler import prompt_grants
    from io_probe import index

    stock = bench / "combined-memory-backup/mel-full-source"
    header = short / "decode-transfer/live-header-layout.json"
    spans = index(stock, read(header), {(l, e) for l in range(48) for e in range(384)})
    with np.load(fixture, allow_pickle=False) as f:
        layout, slots = f["host_bytes"], f["slots"]
    classes = [defaultdict(list) for _ in range(48)]
    for (layer, expert), extents in spans.items():
        signature = tuple((name, end - start) for name, start, end in extents)
        assert sum(n for _, n in signature) == layout[layer].max()
        classes[layer][signature].append(expert)
    prompts, tails, hashes = [], [], {}
    for name, digest in sorted(registry.items()):
        raw = (
            bench
            / "combined-memory-backup/q8-256k/candidate-calibration-routes"
            / (name + ".npz")
        )
        meta = read(raw.with_suffix(".json"))
        assert (
            sha(raw) == digest == meta["artifact_sha256"] and name not in spec["cases"]
        )
        with np.load(raw, allow_pickle=False) as f:
            identity = hashlib.sha256(f["tokens"].astype("<i4").tobytes()).hexdigest()
            assert identity == meta["identity"]["input_sha256"]
            hashes[name] = identity
            routed = f["mel"].transpose(1, 0, 2).copy()
        n = meta["identity"]["prompt_tokens"]
        prompts.append(routed[:n])
        tails.append(routed[n:])
        assert len(tails[-1]) >= 95
    panel = read(short / "descriptors/input.json")
    assert set(hashes.values()).isdisjoint(m["token_sha256"] for m in panel["members"])
    cohorts = list(combinations(range(len(tails)), 4))
    assert len(cohorts) == 70
    prompt = np.stack(
        [
            grant_counts(
                [prompts[i] for i in cohort], prompt_grants, spec["workspace_rows"]
            )
            for cohort in cohorts
        ]
    )
    routes = np.stack(
        [
            np.stack([tails[i][start : start + 63] for i in cohort], axis=2)
            for cohort in cohorts
            for start in (0, 32)
        ]
    )
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        compile_replay(repo, ref, work)
        counts, base = replay(work, routes, layout, slots)
        if file_profile is not None:
            files, weights = file_bytes(spans, layout, read(header)["headers_sha256"])
            late = np.fromfile(work / "late", dtype="u1").reshape(counts.shape)
            priced = {
                k: by_file(c, weights)
                for k, c in (("prompt", prompt), ("decode", counts), ("late", late))
            }
            assert np.array_equal(
                priced["late"].sum(axis=1), base[:, 33:, 0].sum(axis=1)
            )
            save(
                file_profile,
                dict(
                    checkpoint=ref["checkpoint"],
                    policy_sha256=ref["arms"]["77"]["policy_sha256"],
                    registry=registry,
                    cohorts=[list(c) for c in cohorts],
                    starts=[0, 32],
                    files=files,
                    **{k: v.tolist() for k, v in priced.items()},
                ),
            )
        select = choose_mean if mean_credit else choose
        moves = select(
            layout, classes, counts.reshape(70, 2, 48, 384).sum(axis=1), prompt
        )
        candidate = apply(layout, moves)
        _, trial = replay(work, routes, candidate, slots)
    before = np.repeat((prompt * layout).sum(axis=(1, 2)), 2)
    after = np.repeat((prompt * candidate).sum(axis=(1, 2)), 2)
    save(
        output,
        dict(
            checkpoint=ref["checkpoint"],
            policy_sha256=ref["arms"]["77"]["policy_sha256"],
            training=registry,
            training_token_sha256=hashes,
            cohort_count=len(cohorts),
            starts=[0, 32],
            grants_per_window=63,
            mutable_slots=int(slots.sum()),
            fixed_experts=int((layout == 0).sum()),
            source_headers_sha256=sha(header),
            production_source_sha256=ref["production_source_sha256"],
            moves=moves,
            candidate_host_bytes_sha256=hashlib.sha256(
                candidate.astype("<u4").tobytes()
            ).hexdigest(),
            calibration=prices(base, trial, before, after),
            scope=("Same-layer and ordered-shard-size swaps, maximizing summed calibration decode miss credit plus twice prompt incidence. Ties retain the incumbent placement. Held-out routes were excluded from fitting."
                   if mean_credit else
                   "Each swap stays within its layer and exact ordered checkpoint-shard byte counts. The conservative selection requires nonnegative decode and prompt credit for every calibration cohort. The held-out routes were excluded from fitting."),
        ),
    )


def evaluate(repo, c4, fixture, policy, output):
    ref = read(c4 / "c4-expert-transfers.json")
    frozen = read(policy)
    assert (
        frozen["checkpoint"] == ref["checkpoint"]
        and frozen["policy_sha256"] == ref["arms"]["77"]["policy_sha256"]
    )
    with np.load(fixture, allow_pickle=False) as f:
        names = f["names"].tolist()
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4)
        layout, slots = f["host_bytes"], f["slots"]
    candidate = apply(layout, frozen["moves"])
    assert (
        hashlib.sha256(candidate.astype("<u4").tobytes()).hexdigest()
        == frozen["candidate_host_bytes_sha256"]
    )
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        compile_replay(repo, ref, work)
        _, base = replay(work, routes, layout, slots)
        _, trial = replay(work, routes, candidate, slots)
    for i, name in enumerate(names):
        old = ref["arms"]["77"]["cases"][name]
        assert (
            int(base[i, :, 0].sum()) == old["decode_bytes"]
            and int(base[i, 33:, 0].sum()) == old["late_bytes"]
        )
        assert int(base[i, 33:, 1].sum()) == old["late_retained_bytes"]
    grants = c4 / "prompt-grants"
    import gzip

    inputs = json.loads(gzip.decompress((grants / "schedules.json.gz").read_bytes()))
    text = grants / "prompt-routes.txt"
    assert inputs["source_sha256"]["prompt-routes.txt"] == sha(text)
    all_prompts = np.split(
        np.loadtxt(text, dtype="<u2").reshape(-1, 48, 8),
        np.cumsum(inputs["lengths"])[:-1],
    )
    prompt = np.concatenate([all_prompts[i] for i in inputs["c4_slots"]])
    assert (
        hashlib.sha256(prompt.astype("<u4").tobytes()).hexdigest()
        == ref["prompt_sha256"]
    )
    visited = np.zeros_like(layout, dtype=bool)
    for layer in range(48):
        visited[layer, prompt[:, layer].ravel()] = True
    before, after = (
        int(v.sum(where=visited, dtype=np.uint64)) for v in (layout, candidate)
    )
    assert before == ref["arms"]["77"]["prompt_bytes"]
    results = {}
    for i, name in enumerate(names):
        results[name] = dict(
            control_decode_bytes=int(base[i, :, 0].sum()),
            candidate_decode_bytes=int(trial[i, :, 0].sum()),
            control_late_bytes=int(base[i, 33:, 0].sum()),
            candidate_late_bytes=int(trial[i, 33:, 0].sum()),
        )
    save(
        output,
        dict(
            policy_file_sha256=sha(policy),
            fixture_sha256=sha(fixture),
            checkpoint=ref["checkpoint"],
            control_prompt_bytes=before,
            candidate_prompt_bytes=after,
            route_windows=len(names),
            prices=prices(
                base, trial, np.full(len(names), before), np.full(len(names), after)
            ),
            windows=results,
            scope="Held-out frozen Q8 routing, same 426 mutable slots and 6,614 permanent experts. The 33 offset windows overlap. CUDA serving, new sparse page allocation and quality are unmeasured.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for name, parameters in (
        ("fit", ("repo", "c4", "fixture", "short", "bench", "output")),
        ("evaluate", ("repo", "c4", "fixture", "policy", "output")),
    ):
        sub = subs.add_parser(name)
        for param in parameters:
            sub.add_argument(param, type=Path)
        if name == "fit":
            sub.add_argument("--file-profile", type=Path)
            sub.add_argument("--mean-credit", action="store_true")
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    (fit if mode == "fit" else evaluate)(**args)
