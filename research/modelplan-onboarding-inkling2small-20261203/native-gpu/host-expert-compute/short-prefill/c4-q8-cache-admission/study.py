"""Select a causal admission policy on disjoint prefixes, then score untouched decode routes."""

import gzip
import json
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
FIX = SHORT / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
SCHED = SHORT / "kv-c4-k8v5/prompt-grants/schedules.json.gz"
PROMPT = SHORT / "kv-c4-k8v5/prompt-grants/prompt-routes.txt"
BASE = SHORT / "c4-q8-residency-frontier/prefill-first.json"
POLICY = SHORT / "c4-q8-residency-frontier/disk/expert-policy.json"
NATIVE = SHORT / "c1-q8-expert-residency/native"
# horizon, current-grant vote in quarters, prompt prior weight in equivalent grants
ARMS = {
    "native": (0, 0, 0),
    "reconstructed_native": (8, 4, 0),
    "lagged": (8, 1, 0),
    "long": (16, 4, 0),
    "long_lagged": (16, 1, 0),
    "longest_lagged": (32, 1, 0),
    "prompt": (8, 4, 8),
    "prompt_lagged": (8, 1, 8),
    "long_prompt": (16, 4, 16),
    "long_prompt_lagged": (16, 1, 16),
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def priors(prefix):
    assert len(prefix) == 4 and all(p.shape == (64, 48, 8) for p in prefix)
    counts = np.zeros((48, 384), np.uint32)
    for rows in prefix:
        assert (np.diff(np.sort(rows, axis=-1), axis=-1) > 0).all()
        for layer in range(48):
            counts[layer] += np.bincount(rows[:, layer].ravel(), minlength=384).astype(
                np.uint32
            )
    assert np.all(counts.sum(axis=1) == 4 * 64 * 8)
    return counts


def replay(work, routes, prior, layouts, arms):
    results = {}
    for name, array in [("routes", routes), ("prior", prior)]:
        array.astype("<u4").tofile(work / name)
    for layout, (weights, slots) in layouts.items():
        weights.astype("<u4").tofile(work / "prices")
        slots.astype("<u4").tofile(work / "slots")
        out = {}
        for arm in arms:
            subprocess.run(
                [
                    work / "replay",
                    work / "routes",
                    work / "prices",
                    work / "slots",
                    work / "prior",
                    *map(str, ARMS[arm]),
                    work / "counts",
                ],
                check=True,
            )
            out[arm] = np.fromfile(work / "counts", dtype="<u8").reshape(
                len(routes), 63, 48, 2
            )
        results[layout] = out
    return results


def late_gb(row):
    return row[:, 33:, :, 0].sum(axis=2).mean(axis=1) / 1e9


def row_stats(control, candidate):
    a = late_gb(control)
    b = late_gb(candidate)
    change = 100 * (a - b) / a
    return dict(
        control_mean_GB=float(a.mean()),
        candidate_mean_GB=float(b.mean()),
        mean_saved_MB=float((a - b).mean() * 1000),
        min_gain_pct=float(change.min()),
        median_gain_pct=float(np.median(change)),
        max_gain_pct=float(change.max()),
        positive_offsets=int((change > 0).sum()),
        late_retained_mean_GB=float(
            candidate[:, 33:, :, 1].sum(axis=(1, 2)).mean() / 30e9
        ),
        full_decode_saved_GB=float(
            (control[:, :, :, 0].astype(np.int64) - candidate[:, :, :, 0])
            .sum(axis=(1, 2))
            .mean()
            / 1e9
        ),
        per_offset_saved_MB=((a - b) * 1000).tolist(),
        mean_late_saved_MB_by_layer=(
            (control[:, 33:, :, 0].astype(np.int64) - candidate[:, 33:, :, 0]).mean(
                axis=(0, 1)
            )
            / 1e6
        ).tolist(),
    )


def main():
    ref = read(BASE)
    check = read(SHORT / "c4-q8-residency-frontier/disk/disk-check.json")
    assert (
        sha(BASE) == check["study_sha256"]
        and sha(POLICY) == check["native_policy_sha256"]
    )
    for p in (FIX, SCHED, PROMPT):
        assert sha(p) == ref["source_sha256"][str(p.relative_to(SHORT))]
    sch = json.loads(gzip.decompress(SCHED.read_bytes()))
    rows = np.loadtxt(PROMPT, dtype=np.uint16).reshape(-1, 48, 8)
    assert len(rows) == sum(sch["lengths"]) and rows.max() < 384
    histories = np.split(rows, np.cumsum(sch["lengths"])[:-1])
    test_indices = sch["c4_slots"]
    train = [i for i in range(len(histories)) if i not in test_indices]
    assert [sch["cases"][i] for i in test_indices] == ref["held_out"] and len(
        train
    ) == 4
    starts = [
        [64 + (len(histories[i]) - 127) * j // 3 for i in train] for j in range(4)
    ]

    def windows(start):
        return np.stack(
            [histories[i][b : b + 63] for i, b in zip(train, start, strict=True)],
            axis=2,
        ).reshape(63, 48, 32)

    train_routes = np.stack(list(map(windows, starts)))
    train_prior = np.stack(
        [
            priors(
                [
                    histories[i][b - 64 : b]
                    for i, b in zip(train, beginnings, strict=True)
                ]
            )
            for beginnings in starts
        ]
    )
    with np.load(FIX, allow_pickle=False) as f:
        test_routes = (
            f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).reshape(-1, 63, 48, 32)
        )
        prices = f["host_bytes"]
        slots = f["slots"]
        names = f["names"].tolist()
    test_prior = np.repeat(
        priors([histories[i][-64:] for i in test_indices])[None], len(names), axis=0
    )
    expanded = read(POLICY)
    cold = np.broadcast_to(prices.max(axis=1)[:, None], prices.shape).copy()
    for layer, ids in enumerate(expanded["device_resident_ids"]):
        cold[layer, ids] = 0
    cap = np.array(expanded["borrowed_decode_cache_slots"][-1])
    assert slots.sum() == 426 and cap.sum() == 1106
    layouts = {"426": (prices, slots), "1106": (cold, cap)}
    source = read(SHORT / "c4-q8-host-packs/route-fixture-check.json")
    src_files = [NATIVE / "decode_slots.rs", NATIVE / "decode_visits.rs"]
    assert all(sha(p) == source["source_sha256"][p.name] for p in src_files)
    with tempfile.TemporaryDirectory() as directory:
        w = Path(directory)
        for p in [*src_files, HERE / "admission.rs", HERE / "replay.rs"]:
            shutil.copyfile(p, w / p.name)
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "-A",
                "dead_code",
                "-C",
                "opt-level=3",
                w / "replay.rs",
                "-o",
                w / "replay",
            ],
            check=True,
        )
        training = replay(w, train_routes, train_prior, layouts, ARMS)
        gains = {}
        for arm in ARMS:
            gains[arm] = {
                k: float(
                    100 * (1 - late_gb(v[arm]).mean() / late_gb(v["native"]).mean())
                )
                for k, v in training.items()
            }
        for k in layouts:
            np.testing.assert_array_equal(
                training[k]["native"], training[k]["reconstructed_native"]
            )
        # Freeze the winner by the smaller of its traffic gains on the two training layouts.
        winner = max(
            (k for k in ARMS if k != "reconstructed_native"),
            key=lambda a: min(gains[a].values()),
        )
        by_layout = {
            layout: max(
                (k for k in ARMS if k != "reconstructed_native"),
                key=lambda a: gains[a][layout],
            )
            for layout in layouts
        }
        test = replay(
            w,
            test_routes,
            test_prior,
            layouts,
            list(
                dict.fromkeys(
                    ["native", "reconstructed_native", winner, *by_layout.values()]
                )
            ),
        )
        # The old fixture is an independent reference for the production policy's transfer work.
        np.testing.assert_array_equal(
            test["426"]["native"][names.index("synchronous"), :, :, 0].sum(axis=1),
            [
                r["fixture_bytes"]["expert_upload_bytes"]
                for r in source["grant_comparison"]
            ],
        )
        summaries = {}
        specialized = {}
        tally = 0
        for layout, out in test.items():
            np.testing.assert_array_equal(out["native"], out["reconstructed_native"])
            tally += out["native"].size
            expected = ref["arms"][{"426": "0", "1106": "680"}[layout]]["joint"][
                "late_GB"
            ]
            v = late_gb(out["native"])
            np.testing.assert_allclose(
                [v.min(), np.median(v), v.mean(), v.max()],
                [expected[k] for k in ("minimum", "median", "mean", "maximum")],
                rtol=0,
                atol=1e-12,
            )
            summaries[layout] = row_stats(out["native"], out[winner])
            summaries[layout]["synchronous_saved_MB"] = summaries[layout][
                "per_offset_saved_MB"
            ][names.index("synchronous")]
            specialized[layout] = row_stats(out["native"], out[by_layout[layout]])
    return dict(
        checkpoint=sch["checkpoint"],
        source_sha256={
            str(p.relative_to(SHORT)): sha(p)
            for p in [
                FIX,
                SCHED,
                PROMPT,
                BASE,
                POLICY,
                *src_files,
                HERE / "admission.rs",
                HERE / "replay.rs",
            ]
        },
        held_out=ref["held_out"],
        training_cases=[sch["cases"][i] for i in train],
        training_starts=starts,
        arms=ARMS,
        selection="maximize the smaller mean late byte reduction at stock and expanded capacity on the four training windows",
        training_gain_percent=gains,
        selected=winner,
        held_out_offsets=names,
        held_out_results=summaries,
        selected_by_layout=by_layout,
        held_out_by_layout=specialized,
        exact_native_layer_counter_comparisons=tally,
        verified_native_synchronous_grants=63,
        scope="C4 native fixed-size slot admission protects active experts and starts cold. The predictive policy uses only past and current observations. Prompt features, where enabled, use the last 64 prompt tokens per user. Four disjoint prompt histories simulate calibration decode. The 33 held-out offsets all derive from four different actual generated histories. Bytes model native one-step work on those routes; they do not determine the live winner’s throughput. The first eleven grants follow native warm-up.",
    )


if __name__ == "__main__":
    result = main()
    path = HERE / "results.json"
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(path)
    print(result["selected"], result["selected_by_layout"])
    print(
        {
            k: {
                n: r[n]
                for n in (
                    "control_mean_GB",
                    "candidate_mean_GB",
                    "mean_saved_MB",
                    "positive_offsets",
                    "min_gain_pct",
                    "median_gain_pct",
                    "max_gain_pct",
                )
            }
            for k, r in result["held_out_by_layout"].items()
        }
    )
