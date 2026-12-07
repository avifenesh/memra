"""Execute complete CPU expert waves in token and expert order and restore original rank slots."""

import ctypes as ct
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
P = ct.c_void_p
I = ct.c_int
F = ct.c_float


class Plane(ct.Structure):
    _fields_ = [("words", P), ("su", P), ("sv", P), ("k", I), ("n", I), ("bits", I)]


class Expert(ct.Structure):
    _fields_ = [("gate", Plane), ("up", Plane), ("down", Plane), ("weight", F)]


class Pair(ct.Structure):
    _fields_ = [("group", I), ("row", I), ("weight", F)]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def schedule(slots, ids, ordered, capacity=32):
    batches = []
    current = []
    groups = {}
    for slot in slots:
        groups.setdefault(int(ids.flat[slot]) if ordered else slot // 128, []).append(
            slot
        )
    if not ordered:
        return list(groups.values())
    for expert in sorted(groups):
        group = groups[expert]
        for i in range(0, len(group), capacity):
            chunk = group[i : i + capacity]
            if len(current) + len(chunk) > capacity:
                batches.append(current)
                current = []
            current.extend(chunk)
    if current:
        batches.append(current)
    assert sorted(itertools.chain.from_iterable(batches)) == slots
    return batches


def batch_entry(lib):
    launch = lib.memra_ink2_host_batch
    launch.restype = I
    launch.argtypes = [
        ct.POINTER(Expert),
        I,
        ct.POINTER(Pair),
        I,
        P,
        *([I] * 6),
        F,
        F,
        P,
    ]
    return launch


def bench(meta, cap, lib, read_field, threads, with_pmu=None, measure_case=None):
    launch = batch_entry(lib)
    seeds = (0x7FC00A30, 0x7FC00510)
    results = []
    for case in meta["cases"]:
        name = case["name"]
        layer = case["layer"]
        slots = case["slots"]
        x, ids, wt = (cap[name + "-" + k] for k in ("x", "ids", "weights"))
        bank = {}
        owners = []
        bits = 3 if layer < 40 else 4
        for e in sorted({int(ids.flat[s]) for s in slots}):
            planes = []
            for p, k, n in [("w1", 4608, 2304), ("w3", 4608, 2304), ("w2", 2304, 4608)]:
                addresses = []
                for tag in ("trellis", "suh", "svh", "mul1"):
                    key = f"model.llm.layers.{layer}.mlp.experts.{e}.{p}.{tag}"
                    field = meta["fields"][key]
                    raw = read_field(key, field)
                    assert hashlib.sha256(raw).hexdigest() == field["sha256"]
                    a = np.frombuffer(raw, dtype=field["dtype"]).reshape(field["shape"])
                    owners.append(a)
                    if tag == "mul1":
                        assert a.item() == 0x83DCD12D
                    else:
                        addresses.append(a.ctypes.data)
                planes.append(Plane(*addresses, k, n, bits))
            bank[e] = Expert(*planes, 1.0)
        arms = ["token1", "token4", "expert1", "expert4"]
        layout = {}
        for arm in arms:
            layout[arm] = []
            for original_slots in schedule(slots, ids, arm.startswith("expert")):
                gathered = np.asarray(original_slots, dtype=np.intp)
                rows = gathered // 8
                ordered = arm.startswith("expert")
                unique_rows = list(dict.fromkeys(rows.tolist()))
                row_map = {row: i for i, row in enumerate(unique_rows)}
                first = 16 * (original_slots[0] // 128)
                start = first if not ordered else 0
                available = sorted({int(ids.flat[p]) for p in original_slots})
                index = {e: i for i, e in enumerate(available)}
                descriptors = (Expert * len(available))(*(bank[e] for e in available))
                rr = [row_map[r] if ordered else r - start for r in rows]
                assigned = (Pair * len(gathered))(
                    *(
                        Pair(index[int(ids.flat[p])], r, float(wt.flat[p]))
                        for p, r in zip(gathered, rr, strict=True)
                    )
                )
                tmp = np.empty((len(gathered), 4608), "<f4")
                layout[arm].append(
                    (
                        gathered,
                        np.array(unique_rows, np.intp)
                        if ordered
                        else slice(start, min(len(x), start + 16)),
                        descriptors,
                        assigned,
                        tmp,
                    )
                )
        gold_hash = None
        output = np.empty((ids.size, x.shape[1]), "<f4")
        untouched = np.ones(ids.size, bool)
        untouched[slots] = False

        def trial(arm, verify=False, kernel=launch):
            if verify:
                output.view("<u4").fill(seeds[0])
            for ss, rows, experts, pairs, tmp in layout[arm]:
                inputs = x[
                    rows
                ]  # A contiguous token span is a view. An expert batch copies just its selected rows.
                if verify:
                    tmp.view("<u4").fill(seeds[1])
                rc = kernel(
                    experts,
                    len(experts),
                    pairs,
                    len(pairs),
                    inputs.ctypes.data,
                    len(inputs),
                    4608,
                    2304,
                    1,
                    threads,
                    int(arm[-1]),
                    meta["gate_cap"],
                    meta["up_cap"],
                    tmp.ctypes.data,
                )
                assert rc == 0
                output[ss] = tmp
            if verify:
                assert (output.view("<u4")[untouched] == seeds[0]).all()
                active = output[slots]
                assert np.isfinite(active).all()
                return hashlib.sha256(active.tobytes()).hexdigest()

        if measure_case is not None:
            results.append(measure_case(case, trial))
            continue

        for arm in arms:
            value = trial(arm, True)
            if gold_hash is None:
                gold_hash = value
            assert gold_hash == value, (name, arm, gold_hash, value)
        if case["anchor"] and gold_hash != case["anchor"]:
            raise ValueError(
                f"{name} differs from archived sponsored output {gold_hash} vs {case['anchor']}"
            )
        orders = list(itertools.permutations(arms))
        random.Random(719).shuffle(orders)
        trials = []
        for order in orders:
            row = {}
            for arm in order:
                t = time.perf_counter_ns()
                trial(arm)
                row[arm] = (time.perf_counter_ns() - t) / 1e6
            trials.append(row)
        events = {}
        if with_pmu and not case["anchor"]:
            for arm in arms:
                events[arm] = with_pmu(lambda a=arm: trial(a))
        for arm in arms:
            assert trial(arm, True) == gold_hash
        med = statistics.median
        result = {
            "name": name,
            "bits": bits,
            "pairs": len(slots),
            "unique_experts": len(bank),
            "calls": {a: len(v) for a, v in layout.items()},
            "matching_fp32_words_per_arm": len(slots) * 4608,
            "sha256": gold_hash,
            "sponsor_anchor_verified": bool(case["anchor"]),
            "wall_ms": trials,
            "median_ms": {a: med(t[a] for t in trials) for a in arms},
            "paired_expert_over_token_speedup": med(
                t["token4"] / t["expert4"] for t in trials
            ),
            "paired_width4_vs1_expert_order": med(
                t["expert1"] / t["expert4"] for t in trials
            ),
            "expert4_us_per_pair": med(t["expert4"] for t in trials)
            * 1000
            / len(slots),
            "pmu": events,
        }
        results.append(result)
        print(name, result["pairs"], result["median_ms"], flush=True)
    return results


def main(bench_root, out, which):
    read = lambda p: json.loads(p.read_bytes())
    meta = read(out / "fixture.json")
    build = read(out / "build.json")
    prefix = HERE.parents[1] / "transport"
    sys.path.insert(0, str(prefix / "page-size"))
    from measure import module

    aux = module("cpu_profile", prefix / "cpu-gather/measure.py")
    pmu = module("pmu", bench_root / "q8-256k/mel-host-unpack/pmu.py")
    cpus = list(range(8))
    os.sched_setaffinity(0, cpus)
    assert sha(out / (which + ".so")) == build["products"][which]["library_sha256"]
    lib = ct.CDLL(str(out / (which + ".so")))
    assert sha(out / "captures.npz") == meta["captures_sha256"]

    def field(key, v):
        with (bench_root / "mel-full-source" / v["file"]).open("rb") as f:
            f.seek(v["offset"])
            return f.read(v["bytes"])

    affinities = {}

    def counters(run):
        tids = [int(p.name) for p in Path("/proc/self/task").iterdir()]
        observed = sorted([sorted(os.sched_getaffinity(t)) for t in tids])
        assert observed == [[i] for i in cpus], observed
        affinities["cpus"] = observed
        return aux.counters(tids, run, pmu.acknowledged)

    with np.load(out / "captures.npz") as cap:
        rows = bench(meta, cap, lib, field, 8, counters)
    receipt = {
        "scope": "Linux Core Ultra 9 CPU, AVX2 VNNI product with native host-batch rotation, activation and scatter. Timings include input gather, full FFI call and output placement.",
        "threads": 8,
        "affinity": affinities,
        "revision": meta["revision"],
        "fixture_sha256": sha(out / "fixture.json"),
        "library_sha256": sha(out / (which + ".so")),
        "rows": rows,
    }
    (out / "measured.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3])
