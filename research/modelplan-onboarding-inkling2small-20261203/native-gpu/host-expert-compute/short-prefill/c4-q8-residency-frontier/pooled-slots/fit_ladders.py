"""Fit a whole native slot ladder per layer on disjoint prompt routes, then replay held-out decode."""

import gzip
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
SHORT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from frontier import compile_binaries, native_geometry, read, replay, sha, write

SOURCE = HERE.parent / "disk/expert-policy.json"
PROMPTS = SHORT / "kv-c4-k8v5/prompt-grants"
FIXTURE = SHORT / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"


def training():
    info = json.loads(gzip.decompress((PROMPTS / "schedules.json.gz").read_bytes()))
    path = PROMPTS / "prompt-routes.txt"
    assert sha(path) == info["source_sha256"][path.name]
    rows = np.loadtxt(path, dtype=np.uint16).reshape(-1, 48, 8)
    histories = np.split(rows, np.cumsum(info["lengths"])[:-1])
    members = read(SHORT / "descriptors/input.json")["members"]
    assert info["cases"] == [m["case"] for m in members]
    train = [i for i in range(len(members)) if i not in info["c4_slots"]]
    assert (
        len(train) == len(info["c4_slots"]) == 4
        and len({m["token_sha256"] for m in members}) == 8
    )
    starts = [[(len(histories[i]) - 63) * q // 3 for i in train] for q in range(4)]
    cohorts = np.stack(
        [
            np.stack(
                [
                    histories[i][b : b + 63]
                    for i, b in zip(train, positions, strict=True)
                ],
                axis=2,
            )
            for positions in starts
        ]
    )
    return cohorts, [members[i]["token_sha256"] for i in train], starts


def counts(work, routes, cost, caps):
    # Only total uploaded weight bytes enter the fit. Backing provenance affects
    # the other five counters, so it can be zeroed for this output column.
    return replay(
        work,
        4,
        routes,
        cost,
        caps,
        np.zeros(cost.shape, dtype="u1"),
        np.zeros((len(routes), *cost.shape), dtype="u1"),
    )[:, 33:, :, 0]


def fit(work, base, widths, groups, cost, routes):
    # Preserve each class's complete nine-tier physical ladder, including the deep
    # base allocation. One objective weights the short and full context endpoints equally.
    ladders = np.array(
        [base["decode_cache_slots"], *base["borrowed_decode_cache_slots"]]
    )
    levels = np.unique(ladders[[0, -1]])
    train = {
        n: counts(work, routes, cost, np.full(48, n)).sum(axis=(0, 1)) for n in levels
    }
    assigned = np.arange(48)
    cold = (cost > 0).sum(axis=1)
    for group in np.unique(groups):
        layers = np.flatnonzero(groups == group)
        width = int(widths[layers[0]])
        assert np.all(widths[layers] == width)
        score = np.array(
            [
                [
                    sum(int(train[c][l]) for c in ladders[[0, -1], other])
                    for other in layers
                ]
                for l in layers
            ],
            dtype=np.int64,
        )
        assert np.all(score % width == 0)
        score = (
            (score // width) * (len(layers) + 1)
            + 1
            - np.eye(len(layers), dtype=np.int64)
        )
        impossible = ladders[-1, layers][None, :] > cold[layers, None]
        score[impossible] = np.iinfo(np.int64).max // 1024
        left, right = linear_sum_assignment(score)
        assert not np.any(impossible[left, right])
        assigned[layers[left]] = layers[right]
    result = dict(
        base,
        decode_cache_slots=ladders[0, assigned].tolist(),
        borrowed_decode_cache_slots=ladders[1:, assigned].tolist(),
    )
    assert np.array_equal(ladders @ widths, ladders[:, assigned] @ widths)
    return result, assigned


def compare(work, cohorts, cost, widths, base, candidate):
    out = {}
    for depth in (256, 262144):

        def slots(p):
            return (
                p["borrowed_decode_cache_slots"][-1]
                if depth == 256
                else p["decode_cache_slots"]
            )

        old, new = [
            counts(work, cohorts, cost, slots(policy)).sum(axis=2).mean(axis=1)
            for policy in (base, candidate)
        ]
        savings = old - new
        assert np.dot(slots(base), widths) == np.dot(slots(candidate), widths)
        out[str(depth)] = dict(
            stock_GB=old.tolist(),
            candidate_GB=new.tolist(),
            median_paired_MB_saved=float(np.median(savings) / 1e6),
            mean_paired_MB_saved=float(np.mean(savings) / 1e6),
            better=int(np.sum(savings > 0)),
            worse=int(np.sum(savings < 0)),
            equal=int(np.sum(savings == 0)),
            slot_payload_bytes=int(np.dot(slots(base), widths)),
        )
        for field in ("stock_GB", "candidate_GB"):
            out[str(depth)][field] = (np.asarray(out[str(depth)][field]) / 1e9).tolist()
    return out


def main():
    study = read(HERE / "slot-study.json")
    base = read(SOURCE)
    assert sha(SOURCE) == study["source_sha256"][str(SOURCE.relative_to(SHORT.parent))]
    layout = read(SHORT / "c4-q8-host-packs/weight-layout.json")
    widths = np.asarray(layout["expert_bytes_by_layer"])
    full = np.broadcast_to(widths[:, None], (48, 384)).copy()
    cost = full.copy()
    for l, ids in enumerate(base["device_resident_ids"]):
        cost[l, ids] = 0
    routes, hashes, starts = training()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        compile_binaries(work)
        candidate, assigned = fit(
            work, base, widths, np.array(study["class_by_layer"]), cost, routes
        )
        budget = read(SHORT / "c4-shard-backing/control/placement.json")["budget"]
        charges = []
        for policy in (base, candidate):
            fixed_base_shared, tier_lines = native_geometry(work, budget, full, policy)
            previous = np.asarray(policy["decode_cache_slots"])
            pages = []
            for line, tier in zip(
                tier_lines, policy["borrowed_decode_cache_slots"], strict=True
            ):
                payload, physical, offsets = line.split(" ", 2)
                sizes = (tier - previous) * widths
                layer_offsets = np.concatenate(([0], np.cumsum(sizes)[:-1]))
                assert int(payload) == sizes.sum()
                assert json.loads(offsets) == layer_offsets.tolist()
                pages.append(int(physical))
                previous = np.asarray(tier)
            charges.append(
                dict(
                    fixed_base_shared_bytes=fixed_base_shared, tier_physical_bytes=pages
                )
            )
        assert charges[0] == charges[1]
        fit_path = HERE / "fitted-expert-policy.json"
        write(fit_path, candidate)
        trained = compare(work, routes, cost, widths, base, candidate)
        assert sum(r["mean_paired_MB_saved"] for r in trained.values()) >= -1e-8
        # The complete policy has now been selected and saved. Test routes are opened only here.
        assert (
            sha(FIXTURE)
            == study["source_sha256"][str(FIXTURE.relative_to(SHORT.parent))]
        )
        with np.load(FIXTURE, allow_pickle=False) as f:
            test = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4)
            names = f["names"].tolist()
        evaluated = compare(work, test, cost, widths, base, candidate)
        archive = read(HERE.parent / "prefill-first.json")["arms"]["680"]["joint"][
            "late_GB"
        ]
        before = evaluated["256"]["stock_GB"]
        assert (
            abs(np.mean(before) - archive["mean"]) < 1e-12
            and abs(np.median(before) - archive["median"]) < 1e-12
        )
        write(
            HERE / "trained-ladder-results.json",
            dict(
                checkpoint=study["checkpoint"],
                training_token_sha256=hashes,
                training_starts=starts,
                source=sha(SOURCE),
                frozen_policy_sha256=sha(fit_path),
                native_transfer_replay_sha256=sha(HERE.parent / "replay.rs"),
                fitting_code_sha256=sha(Path(__file__)),
                heldout_fixture_sha256=sha(FIXTURE),
                heldout_scenarios=names,
                donor_layer_for_each_layer=assigned.tolist(),
                training=trained,
                heldout=evaluated,
                native_gpu_byte_charges=charges[0],
                validated_native_per_layer_offsets=True,
                scope="Four correlated windows from four independent prompt histories for fitting. Evaluation uses 33 correlated decode offsets of four different users. Online native decayed admission, empty initial cache, 30 late grants. Deep uses the full KV slot budget and short routes. No serving throughput or quality measurement.",
            ),
        )


if __name__ == "__main__":
    main()
