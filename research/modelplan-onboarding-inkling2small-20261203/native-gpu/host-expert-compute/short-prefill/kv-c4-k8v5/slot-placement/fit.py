"""Fit the existing borrowed-slot ladders on calibration routes and check held-out C4 transfers."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REVISION = "981bdb4d981a5d104436a23e9e54768017b47522"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def training(bench, registry, panel):
    tails = []
    for name, expected in sorted(registry["training"].items()):
        path = (
            bench
            / "combined-memory-backup/q8-256k/candidate-calibration-routes"
            / (name + ".npz")
        )
        meta = read(path.with_suffix(".json"))
        assert expected == sha(path) == meta["artifact_sha256"]
        with np.load(path, allow_pickle=False) as f:
            token_hash = hashlib.sha256(f["tokens"].astype("<i4").tobytes()).hexdigest()
            assert (
                token_hash
                == registry["training_token_sha256"][name]
                == meta["identity"]["input_sha256"]
            )
            assert name not in {m["case"] for m in panel} and token_hash not in {
                m["token_sha256"] for m in panel
            }
            tail = f["mel"].transpose(1, 0, 2)[meta["identity"]["prompt_tokens"] :]
            assert len(tail) >= 95
            tails.append(tail.copy())
    assert len(tails) == 8
    return np.stack(
        [
            np.stack([tails[i][start : start + 63] for i in c], axis=2)
            for c in combinations(range(8), 4)
            for start in (0, 32)
        ]
    ).astype("<u4")


def curves(work, routes, layout, capacities, jobs):
    rpath = work / "routes"
    assert routes.shape[1:] == (63, 48, 4, 8) and routes.max() < 384
    routes.astype("<u4").tofile(rpath)
    layout.astype("<u4").tofile(work / "sizes")

    def price(cap):
        cpath, out = (work / f"{stem}-{cap}" for stem in ("cap", "out"))
        np.full(48, cap, "<u4").tofile(cpath)
        subprocess.run([work / "replay", rpath, work / "sizes", cpath, out], check=True)
        data = np.fromfile(out, "<u8").reshape(len(routes), 63, 48, 4)
        out.unlink()
        # Columns are total uploads and persistent-slot fills for each of the two native schedules.
        return np.stack((data.sum(axis=1), data[:, 33:].sum(axis=1)), axis=2)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return np.stack(list(pool.map(price, capacities)), axis=0)


def fit_ladders(train, plan, widths):
    base = np.asarray(plan["decode_cache_slots"])
    tiers = np.asarray(plan["borrowed_decode_cache_slots"])
    bonus = tiers - base
    assert bonus.shape == (8, 48) and np.all(np.diff(bonus, axis=0) >= 0)
    perm = np.arange(48)
    # Half the weight goes to the largest tier, the rest to the smaller borrowed tiers.
    # Score both native retention schedules equally on the last 30 decode grants.
    score = train[:, :, :, 1, [0, 2]].sum(axis=(1, 3), dtype=np.uint64)
    for stride in np.unique(widths):
        group = np.flatnonzero(widths == stride)
        matrix = np.zeros((len(group), len(group)), dtype=np.int64)
        for i, layer in enumerate(group):
            for j, donor in enumerate(group):
                needed = base[layer] + bonus[:, donor]
                costs = score[needed, layer]
                matrix[i, j] = int(costs[:-1].sum()) + 7 * int(costs[-1])
        # Transfers are multiples of the physical stride. Preserve incumbent ladders on ties.
        assert np.all(matrix % int(stride) == 0)
        cost = matrix // int(stride) * (len(group) + 1)
        cost += 1 - np.eye(len(group), dtype=np.int64)
        left, right = linear_sum_assignment(cost)
        assert np.array_equal(left, np.arange(len(group)))
        assert int(matrix[left, right].sum()) <= int(np.trace(matrix))
        perm[group] = group[right]
    result = base + bonus[:, perm]
    assert np.all(widths[perm] == widths) and len(set(perm)) == 48
    assert np.array_equal(tiers.sum(axis=1), result.sum(axis=1))
    assert np.array_equal(tiers @ widths, result @ widths)
    return perm, result


def compare(data, old, new):
    rows = np.arange(48)
    before, after = (data[tier, :, rows].sum(axis=0) for tier in (old, new))

    def delta(a, b):
        assert np.all(a > 0)
        reduced = 1.0 - b.astype("f8") / a
        return {
            "min": float(reduced.min()),
            "median": float(np.median(reduced)),
            "max": float(reduced.max()),
            "less": int((b < a).sum()),
            "equal": int((b == a).sum()),
            "more": int((b > a).sum()),
        }

    summary = {
        f"{period}_{mode}_{field}": delta(before[:, idx, col], after[:, idx, col])
        for idx, period in enumerate(("full", "late"))
        for col, (mode, field) in enumerate(
            (
                ("four", "uploads"),
                ("four", "fills"),
                ("decayed", "uploads"),
                ("decayed", "fills"),
            )
        )
    }
    return before, after, summary


def allocate(cost, widths, lower, upper, stock):
    """Minimize the sum of layer costs at exactly the stock count for each stride."""
    result = np.zeros_like(stock)
    for width in np.unique(widths):
        group = np.flatnonzero(widths == width)
        budget = int(stock[group].sum())
        choices = np.zeros((len(group), budget + 1), dtype=np.int16)
        infinity = np.iinfo(np.int64).max // 4
        previous = np.full(budget + 1, infinity, dtype=np.int64)
        previous[0] = 0
        tie_scale = len(group) * len(cost) + 1
        for index, layer in enumerate(group):
            current = np.full_like(previous, infinity)
            assert np.all(cost[:, layer] % width == 0)
            for count in range(int(lower[layer]), min(budget, int(upper[layer])) + 1):
                score = int(cost[count, layer]) // int(width) * tie_scale + abs(
                    count - int(stock[layer])
                )
                candidate = previous[: budget + 1 - count] + score
                improve = candidate < current[count:]
                np.copyto(current[count:], candidate, where=improve)
                np.copyto(choices[index, count:], count, where=improve)
            previous = current
        assert previous[budget] < infinity
        for index in reversed(range(len(group))):
            count = int(choices[index, budget])
            result[group[index]] = count
            budget -= count
        assert budget == 0
    assert np.all((result >= lower) & (result <= upper))
    assert result.sum() == stock.sum() and result @ widths == stock @ widths
    return result


def check_allocator():
    def objective(v, cost, stock):
        return (int(cost[v, np.arange(len(v))].sum()), int(np.abs(v - stock).sum()))

    rng = np.random.default_rng(428)
    widths = np.array([3, 4, 3, 4])
    for _ in range(64):
        lower = rng.integers(0, 3, 4)
        upper = lower + rng.integers(0, 4, 4)
        stock = rng.integers(lower, upper + 1)
        cost = rng.integers(0, 30, (int(upper.max()) + 1, 4)) * widths
        actual = allocate(cost, widths, lower, upper, stock)
        possible = (
            np.array(v)
            for v in product(
                *(range(a, b + 1) for a, b in zip(lower, upper, strict=True))
            )
        )

        assert objective(actual, cost, stock) == min(
            objective(v, cost, stock)
            for v in possible
            if v.sum() == stock.sum() and v @ widths == stock @ widths
        )


def fit_free(train, current, widths, base):
    cost = train[:, :, :, 1, [0, 2]].sum(axis=(1, 3), dtype=np.uint64)
    answer = np.empty_like(current)
    upper = np.full_like(base, len(cost) - 1)
    for index in reversed(range(len(current))):
        answer[index] = allocate(cost, widths, base, upper, current[index])
        upper = answer[index]
    assert np.array_equal(
        np.diff(np.vstack((base, current)), axis=0) @ widths,
        np.diff(np.vstack((base, answer)), axis=0) @ widths,
    )
    return answer


def hindsight(heldout, current, widths, base):
    late = heldout[:, :, :, 1, :]
    layers = np.arange(len(base))
    upper = np.full_like(base, len(late) - 1)
    bounds = {}
    for mode, col in (("four", 0), ("decayed", 2)):
        pairs = []
        for window in range(late.shape[1]):
            cost = late[:, window, :, col]
            best = allocate(cost, widths, base, upper, current)
            after = int(cost[best, layers].sum())
            before = int(cost[current, layers].sum())
            assert after <= before
            pairs.append([before, after])
        change = [1 - after / before for before, after in pairs]
        bounds[mode] = {
            "min": min(change),
            "median": float(np.median(change)),
            "max": max(change),
            "bytes": pairs,
        }
    return bounds


def run(repo, c4, source, bench, methods, out, jobs):
    reference = read(c4 / "c4-native-retention-report.json")
    registry_path = c4 / "fixed-residency/frozen-policy.json"
    registry = read(registry_path)
    fixture = c4 / "c4-retention-routes.npz"
    stock_file = (
        source
        / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json"
    )
    stock = read(stock_file)
    assert (
        sha(stock_file) == registry["policy_sha256"]
        and sha(fixture) == reference["fixture_sha256"]
    )
    with np.load(fixture, allow_pickle=False) as f:
        layout = f["host_bytes"].copy()
        current = np.array(stock["borrowed_decode_cache_slots"])
        assert np.array_equal(f["slots"], current[-1]) and current[-1].sum() == 426
    assert all(
        set(np.flatnonzero(row == 0)) == set(stock["device_resident_ids"][l])
        for l, row in enumerate(layout)
    )
    widths = layout.max(axis=1).astype(np.int64)
    base = np.array(stock["decode_cache_slots"])
    # Four clients route up to 32 different experts per layer in one grant.
    # This explicitly bounds the wider fit and its per-window hindsight comparator.
    ceiling = 32
    assert ceiling <= (layout > 0).sum(axis=1).min()
    check_allocator()
    capacities = range(ceiling + 1)
    train_routes = training(
        bench, registry, read(source / "descriptors/input.json")["members"]
    )
    assert train_routes.shape[0] == 140
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copyfile(methods / "retention.rs", work / "main.rs")
        for name, expected in reference["production_source_sha256"].items():
            if name not in {"decode_visits.rs", "decode_slots.rs"}:
                continue
            target = work / name
            target.write_bytes(
                subprocess.check_output(
                    [
                        "git",
                        "-C",
                        repo,
                        "show",
                        f"{REVISION}:crates/memra-engine/src/inkling2_gpu/{name}",
                    ]
                )
            )
            assert sha(target) == expected
        subprocess.run(
            ["rustc", "-O", "--edition=2024", work / "main.rs", "-o", work / "replay"],
            check=True,
        )
        train = curves(work, train_routes, layout, capacities, jobs)
        perm, fitted = fit_ladders(train, stock, widths)
        free = fit_free(train, current, widths, base)
        assert np.all(fitted[0] >= base) and np.all(np.diff(fitted, axis=0) >= 0)
        assert np.all(fitted[-1] <= (layout > 0).sum(axis=1))
        saved = {
            "checkpoint": registry["checkpoint"],
            "stock_policy_sha256": sha(stock_file),
            "training_manifest_sha256": sha(registry_path),
            "training": registry["training"],
            "native_revision": REVISION,
            "native_source_sha256": reference["production_source_sha256"],
            "replay_sha256": sha(methods / "retention.rs"),
            "fit_sha256": sha(Path(__file__)),
            "training_windows": len(train_routes),
            "capacity_curve_max": ceiling,
            "donor_layers": perm.tolist(),
            "borrowed_decode_cache_slots": fitted.tolist(),
            "base_slots": base.tolist(),
            "tier_slot_counts": current.sum(axis=1).tolist(),
            "tier_increment_bytes": (
                np.diff(np.vstack((base, fitted)), axis=0) @ widths
            ).tolist(),
            "free_borrowed_decode_cache_slots": free.tolist(),
            "exhaustive_allocator_checks": 64,
            "free_training_results": [
                compare(train, old, new)[2]
                for old, new in zip(current, free, strict=True)
            ],
            "training_results": [
                compare(train, old, new)[2]
                for old, new in zip(current, fitted, strict=True)
            ],
        }
        save(out / "fit.json", saved)
        # Calibration is frozen before opening held-out route rows.
        with np.load(fixture, allow_pickle=False) as f:
            names = f["names"].tolist()
            routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u4")
        assert len(names) == 33 and set(names) == set(reference["cases"])
        heldout = curves(work, routes, layout, capacities, jobs)
        tiers = []
        for original, candidate, alternative in zip(current, fitted, free, strict=True):
            before, after, summary = compare(heldout, original, candidate)
            _, free_after, free_summary = compare(heldout, original, alternative)
            tiers.append(
                {
                    "summary": summary,
                    "slots": int(original.sum()),
                    "free_summary": free_summary,
                }
            )
        crosscheck = ("native_full", "native_late", "decayed_full", "decayed_late")
        for index, name in enumerate(names):
            prior = reference["cases"][name]
            assert [
                int(before[index, period, col]) for col in (0, 2) for period in (0, 1)
            ] == [prior[k] for k in crosscheck]
        result = {
            "fit_sha256": sha(out / "fit.json"),
            "fixture_sha256": sha(fixture),
            "reference_sha256": sha(c4 / "c4-native-retention-report.json"),
            "windows": names,
            "tiers": tiers,
            "final_baseline_bytes": before.tolist(),
            "final_candidate_bytes": after.tolist(),
            "absolute_axis_order": [
                "full/late",
                "four uploads/fills, decayed uploads/fills",
            ],
            "final_free_candidate_bytes": free_after.tolist(),
            "final_hindsight_best": hindsight(heldout, current[-1], widths, base),
            "scope": "Frozen four-user Q8 routing decisions on the same checkpoint. Byte traffic with CPU native cache logic; held-out windows overlap.",
        }
        save(out / "heldout.json", result)
        print(json.dumps(tiers[-1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "c4", "source", "bench", "methods", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--jobs", type=int, default=min(4, len(os.sched_getaffinity(0))))
    run(**vars(ap.parse_args()))
