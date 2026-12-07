"""Attribute sustained C8 expert transfers and fit an equal-byte, C8-specific slot allocation."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parents[1]
DEPTH = 33
MAX_SLOTS = 64
CHECKPOINT = "16555f40a5860090da898f1bafec667a271fc402"


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def schedule(tails, offsets, slots):
    assert len(set(slots)) == len(slots)
    rows = [tails[i][offsets[i]:offsets[i] + DEPTH] for i in slots]
    assert all(r.shape == (DEPTH, 48, 8) for r in rows)
    return np.ascontiguousarray(np.stack(rows, axis=2), dtype="<u4")


class Replay:
    def __init__(self, work, native, size_file):
        self.work = work
        self.sizes = size_file
        shutil.copyfile(native, work / "decode_slots.rs")
        shutil.copyfile(HERE / "census.rs", work / "census.rs")
        subprocess.run(["rustc", "--edition=2024", "-O", work / "census.rs", "-o", work / "replay"], check=True)

    def run(self, rows, caps=None, max_slots=MAX_SLOTS):
        rows.tofile(self.work / "rows")
        if caps is None:
            mode, argument = "curve", str(max_slots)
        else:
            mode, argument = "observed", self.work / "caps"
            np.asarray(caps, dtype="<u4").tofile(argument)
        path = self.work / "result"
        subprocess.run([self.work / "replay", mode, self.sizes, self.work / "rows",
                        str(rows.shape[2]), argument, path], check=True)
        if caps is None:
            return np.fromfile(path, "<u8").astype("i8").reshape(48, max_slots + 1, 2)
        return np.fromfile(path, "u1").reshape(len(rows), 48, 384)


def fit_group(curves, layers, previous, stock, budget):
    """Exact integer allocation within one physical expert size. Prefer stock on objective ties."""
    assert sum(previous[l] for l in layers) <= budget
    options = {0: (0, 0, ())}
    for layer in layers:
        nxt = {}
        for used, (cost, change, path) in options.items():
            for cap in range(previous[layer], min(MAX_SLOTS, budget - used) + 1):
                trial = (cost + int(curves[layer, cap]), change + abs(cap - stock[layer]), path + (cap,))
                if used + cap not in nxt or trial < nxt[used + cap]:
                    nxt[used + cap] = trial
        options = nxt
    return options[budget][2]


def fit(training, tiers, widths):
    curves = sum(row.sum(axis=2) for row in training.values())
    fitted = []
    previous = [0] * 48
    for stock in tiers:
        candidate = previous.copy()
        for size in sorted(set(widths.tolist())):
            layers = np.flatnonzero(widths == size).tolist()
            chosen = fit_group(curves, layers, previous, stock, sum(stock[l] for l in layers))
            for layer, cap in zip(layers, chosen, strict=True):
                candidate[layer] = cap
        assert np.all(np.asarray(previous) <= candidate)
        assert sum(candidate) == sum(stock) and int(widths @ candidate) == int(widths @ stock)
        fitted.append(candidate)
        previous = candidate
    return fitted


def price(curve, tiers, fitted):
    result = {}
    for stock, trial in zip(tiers, fitted, strict=True):
        a, b = (curve[np.arange(48), counts].sum(axis=0) for counts in (stock, trial))
        result[sum(stock)] = {"stock": a.tolist(), "candidate": b.tolist(),
                              "stock_minus_candidate": (a - b).tolist()}
    return result


def census(rows, states, sizes, archive, historical):
    last = np.full((48, 384), -1, dtype=int)
    per_step = []
    misses = states >= 3
    actual = (misses * sizes).sum(axis=2)
    observed_ids = np.zeros_like(states, dtype="i8")
    for t in range(DEPTH):
        for layer in range(48):
            np.add.at(observed_ids[t, layer], rows[t, layer].ravel(), 1)
    assert np.array_equal(observed_ids > 0, states > 0)
    assert np.array_equal((states > 0) & (sizes == 0), states == 1)
    one = observed_ids * sizes
    contributions = {
        "cold_bytes_before_deduplication": one.sum(axis=2),
        "bytes_saved_by_sharing_across_users": (one - (states > 0) * sizes).sum(axis=2),
        "bytes_saved_by_retained_hits": ((states == 2) * sizes).sum(axis=2),
        "unique_cold_bytes": ((states > 0) * sizes).sum(axis=2),
        "fill_bytes": ((states == 3) * sizes).sum(axis=2),
        "bypass_bytes": ((states == 4) * sizes).sum(axis=2),
        "h2d_bytes": actual,
    }
    assert np.array_equal(actual, contributions["cold_bytes_before_deduplication"]
                          - contributions["bytes_saved_by_sharing_across_users"] - contributions["bytes_saved_by_retained_hits"])
    for horizon, gold in archive["horizons"].items():
        n = int(horizon)
        for ours, original in (("unique_cold_bytes", "original_bytes"), ("fill_bytes", "cold_slot_fill_bytes"),
                               ("bypass_bytes", "banked_staging_bytes"), ("bytes_saved_by_retained_hits", "saved_bytes")):
            assert int(contributions[ours][:n].sum()) == gold[original]
    ages = []
    for t in range(DEPTH):
        elapsed = t - last
        bins = {"first_observed": last < 0, "previous_step": (last >= 0) & (elapsed == 1),
                "two_to_four_steps": (last >= 0) & (elapsed >= 2) & (elapsed <= 4),
                "five_or_more_steps": (last >= 0) & (elapsed >= 5)}
        costs = {k: int((misses[t] * mask * sizes).sum()) for k, mask in bins.items()}
        assert sum(costs.values()) == actual[t].sum()
        ages.append(costs)
        last[states[t] > 0] = t
        per_step.append({"step": t + 1, "distinct_input_tokens": historical["distinct_teacher_forced_input_ids_per_step"][t],
                         "unique_layer_experts": int((states[t] > 0).sum()),
                         "permanent_rank_hits": int(observed_ids[t][states[t] == 1].sum()),
                         "retained_hits": int((states[t] == 2).sum()), "miss_count": int(misses[t].sum()),
                         "miss_age_bytes": costs, **{name: int(v[t].sum()) for name, v in contributions.items()}})
    windows = {}
    for name, win in (("opening", slice(0, 11)), ("continuation", slice(11, 33))):
        windows[name] = {key: float(v[win].sum(axis=1).mean()) for key, v in contributions.items()}
        windows[name]["miss_age_bytes_per_step"] = {key: float(np.mean([r[key] for r in ages[win]])) for key in ages[0]}
        windows[name]["permanent_rank_hit_fraction"] = sum(r["permanent_rank_hits"] for r in per_step[win]) / (len(per_step[win]) * 48 * 8 * 8)
    by_layer = actual[11:].mean(axis=0) - actual[:11].mean(axis=0)
    by_expert = (misses[11:].mean(axis=0) - misses[:11].mean(axis=0)) * sizes
    return {"per_step": per_step, "windows": windows, "mean_h2d_increase_bytes_by_layer": by_layer.tolist(),
            "largest_expert_increases": [
                {"layer": int(l), "expert": int(e), "increase_bytes_per_step": float(by_expert[l, e])}
                for l, e in zip(*np.unravel_index(np.argsort(-by_expert.ravel())[:20], by_expert.shape), strict=True)]}


def train(repo, q, dest):
    spec = read(SHORT / "descriptors/input.json")
    policy_file = q / "mel-temporal-reuse/policy.json"
    costs = policy_file.with_name("sizes.bin")
    source = read(SHORT / "retained-transfer/replay.json")
    assert digest(costs.read_bytes()) == spec["sizes_sha256"] == source["sizes_sha256"]
    assert digest(policy_file.read_bytes()) == source["policy_sha256"]
    policy = read(policy_file)
    sizes = np.fromfile(costs, "<u4").reshape(48, 384).astype("i8")
    widths = sizes.max(axis=1)
    assert np.all((sizes == widths[:, None]) | (sizes == 0))
    tiers = [policy["decode_cache_slots"], *policy["borrowed_decode_cache_slots"]]
    registry = read(SHORT / "retained-transfer/admission/calibration.json")["calibration"]
    assert len(registry) == 8 and set(registry).isdisjoint(m["case"] for m in spec["members"])
    tails = []
    for name, identity in sorted(registry.items()):
        path = q / "candidate-calibration-routes" / (name + ".npz")
        meta = read(path.with_suffix(".json"))
        assert digest(path.read_bytes()) == identity == meta["artifact_sha256"]
        with np.load(path, allow_pickle=False) as data:
            split = meta["identity"]["prompt_tokens"]
            assert digest(data["tokens"].astype("<i4").tobytes()) == meta["identity"]["input_sha256"]
            tails.append(data["mel"][:, split:].transpose(1, 0, 2))
    native = repo / "crates/memra-engine/src/inkling2_gpu/decode_slots.rs"
    assert all(len(t) >= DEPTH + 56 for t in tails)
    scenarios = {"synchronous": [0] * 8, "staggered": list(range(0, 64, 8))}
    with tempfile.TemporaryDirectory() as temp:
        exe = Replay(Path(temp), native, costs)
        training = {k: exe.run(schedule(tails, offsets, range(8))) for k, offsets in scenarios.items()}
    result = fit(training, tiers, widths)
    save(dest / "fit.json", {"checkpoint": CHECKPOINT, "slots_sha256": digest(native.read_bytes()),
         "policy_sha256": source["policy_sha256"], "sizes_sha256": source["sizes_sha256"], "training": registry,
         "training_order": sorted(registry), "offsets": scenarios,
         "objective": "Minimize equal-weight total H2D on two independent-calibration C8 scenarios over 33 steps at each tier. Preserve slot counts within each byte width, nesting across tiers and stock on ties. Max 64 slots/layer.",
         "candidate_slots": result, "training_prices": {k: price(v, tiers, result) for k, v in training.items()}})


def evaluate(repo, q, dest):
    fit_file = dest / "fit.json"
    candidate = read(fit_file)
    policy_file = q / "mel-temporal-reuse/policy.json"
    costs = policy_file.with_name("sizes.bin")
    native = repo / "crates/memra-engine/src/inkling2_gpu/decode_slots.rs"
    assert digest(native.read_bytes()) == candidate["slots_sha256"]
    assert digest(policy_file.read_bytes()) == candidate["policy_sha256"] and digest(costs.read_bytes()) == candidate["sizes_sha256"]
    policy = read(policy_file)
    tiers = [policy["decode_cache_slots"], *policy["borrowed_decode_cache_slots"]]
    sizes = np.fromfile(costs, "<u4").reshape(48, 384).astype("i8")
    spec = read(SHORT / "descriptors/input.json")
    sys.path[:0] = [str(SHORT / "host-registration"), str(q / "fixed-sharded-waves")]
    from replay import suffixes
    tails = suffixes(q, spec)
    rows = schedule(tails, [0] * 8, range(8))
    prior = read(SHORT / "retained-transfer/replay.json")["cohorts"]["c8_joint"]
    assert digest(rows.tobytes()) == prior["routes_sha256"]
    history = read(SHORT / "retained-transfer/elastic/heldout.json")
    assert history["checkpoint"] == candidate["checkpoint"] and history["calibration"] == candidate["training"]
    assert set(history["cases"]) == {m["case"] for m in spec["members"]}
    stagger = [min(i * 8, len(t) - DEPTH) for i, t in enumerate(tails)]
    scenarios = {"C8-synchronous": (range(8), [0] * 8), "C8-staggered": (range(8), stagger)}
    for u in range(8):
        scenarios[f"C1-{u}"] = ([u], [0] * 8)
    for u in range(0, 8, 2):
        scenarios[f"C2-{u}-{u+1}"] = ([u, u+1], [0] * 8)
    with tempfile.TemporaryDirectory() as temp:
        exe = Replay(Path(temp), native, costs)
        observed = exe.run(rows, tiers[-1])
        breakdown = census(rows, observed, sizes, prior["tiers"][-1], history)
        checks = {}
        for name, (cohort, offsets) in scenarios.items():
            stream = schedule(tails, offsets, cohort)
            curve = exe.run(stream, max_slots=max(max(row) for row in [*tiers, *candidate["candidate_slots"]]))
            checks[name] = {"route_sha256": digest(stream.tobytes()), "slots": list(cohort), "offsets": offsets,
                            "prices": price(curve, tiers, candidate["candidate_slots"])}
    prices = checks["C8-synchronous"]["prices"][349]["stock"]
    assert prices == [sum(r["h2d_bytes"] for r in breakdown["per_step"][win]) for win in (slice(0, 11), slice(11, 33))]
    save(dest / "study.json", {"fit_sha256": digest(fit_file.read_bytes()), "native_slot_sha256": candidate["slots_sha256"],
         "route_sha256": prior["routes_sha256"], "history_provenance": history["cases"],
         "members": [m["case"] for m in spec["members"]], "prices": checks, "stock_349": breakdown,
         "scope": "CPU replay using the production retain_routed implementation. Opening is 11 steps, continuation is 22. Caches start empty. Mel routes are teacher-forced on these recorded answer histories. No GPU timings."})


if __name__ == "__main__":
    mode, repo, q, dest = sys.argv[1:]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    {"fit": train, "test": evaluate}[mode](Path(repo), Path(q), dest)
