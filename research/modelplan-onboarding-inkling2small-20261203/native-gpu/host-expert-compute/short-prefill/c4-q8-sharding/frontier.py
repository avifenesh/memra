"""Price whole-expert CPU sharding while preserving every native retained-slot fill."""

from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROW_BYTES = 4608 * 4
STEP_S = 4 / 100


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def max_savings(products):
    """Maximum net H2D bytes saved at each allowed number of CPU rank products."""
    pairs = sum(count * uses for (size, uses), count in products.items())
    best = np.zeros(pairs + 1, dtype=np.int64)
    for (size, uses), count in products.items():
        assert size > uses * ROW_BYTES and 1 <= uses <= 4
        group = 1
        while count:
            n = min(group, count)
            cost = n * uses
            saved = n * (size - uses * ROW_BYTES)
            best[cost:] = np.maximum(best[cost:], best[:-cost] + saved)
            count -= n
            group *= 2
    assert (np.diff(best) >= 0).all()
    return best


def validate():
    for repeats in product(range(3), repeat=4):
        items = [(size, uses) for (size, uses), n in zip(
            ((12_200_000, 1), (12_200_000, 3), (16_300_000, 2), (16_300_000, 4)), repeats, strict=True)
                 for _ in range(n)]
        got = max_savings(Counter(items))
        want = np.zeros_like(got)
        for mask in range(1 << len(items)):
            selected = [it for i,it in enumerate(items) if mask & (1 << i)]
            cost = sum(u for _,u in selected)
            saved = sum(s-u*ROW_BYTES for s,u in selected)
            want[cost:] = np.maximum(want[cost:], saved)
        np.testing.assert_array_equal(got, want)


def native(repo, commit, routes, prices, caps, decayed):
    with tempfile.TemporaryDirectory() as t:
        work = Path(t)
        sources = {}
        for filename in ("decode_slots.rs", "decode_visits.rs"):
            raw = subprocess.check_output(["git", "-C", repo, "show",
                f"{commit}:crates/memra-engine/src/inkling2_gpu/{filename}"])
            (work/filename).write_bytes(raw)
            sources[filename] = hashlib.sha256(raw).hexdigest()
        (work/"main.rs").write_bytes((HERE/"misses.rs").read_bytes())
        flags = ["--cfg", "decayed"] if decayed else []
        subprocess.run(["rustc", "--edition=2024", "-O", *flags, work/"main.rs", "-o", work/"misses"], check=True)
        for name, values in (("routes", routes), ("prices", prices), ("caps", caps)):
            values.astype("<u4").tofile(work/name)
        subprocess.run([work/"misses", work/"routes", work/"prices", work/"caps", work/"classified"], check=True)
        return np.fromfile(work/"classified", np.uint8).reshape(routes.shape), sources


def analyze(short, repo, cpu_result, output):
    validate()
    fixture = short/"kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    archive = short/"kv-c4-k8v5/cache-retention/c4-native-retention-report.json"
    baseline = short/"kv-c4-k8v5/kv-serving.json"
    budget_path = short/"c4-q8-scaling/target-budget.json"
    transport_path = short/"transport/report.json"
    prior, control, budget, cpu, transport = [json.loads(p.read_bytes()) for p in (archive,baseline,budget_path,cpu_result,transport_path)]
    assert prior["fixture_sha256"] == sha(fixture)
    assert prior["checkpoint"] == control["checkpoint"] == cpu["checkpoint"] == budget["checkpoint"]
    assert prior["policy_sha256"] == control["policy_sha256"]
    assert transport["link"] == f'{budget["gpu"]["name"]}, 5, 16'
    rate_map = dict(pcie_line_rate=budget["line_rate_GB_s"],
        registered_host_copy_replay=max(transport["arms"][k]["end_to_end_gb_s"] for k in ("registered-8","registered-16")),
        historical_eight_user_copy_active=budget["historical_copy_active_GB_s"])
    with np.load(fixture, allow_pickle=False) as f:
        routes = f["rows"][f["indexes"]].transpose(0,1,3,2,4).reshape(-1,63,48,32)
        prices, caps, names = f["host_bytes"], f["slots"], f["names"].tolist()
    assert routes.shape == (33,63,48,32) and caps.sum() == 426
    decayed_build = short/"c4-decayed-retention/cache-build.json"
    candidate = json.loads(decayed_build.read_bytes())
    commits = dict(stock=control["build"]["native_commit"], decayed=candidate["native_commit"])
    result = dict(checkpoint=control["checkpoint"], commits=commits, policy_sha256=prior["policy_sha256"],
        input_sha256={p.name:sha(p) for p in (fixture, archive, baseline, budget_path, transport_path, cpu_result, decayed_build)},
        method_sha256={p:sha(HERE/p) for p in ("frontier.py","misses.rs")},
        rates_GB_s=rate_map, step_budget_ms=STEP_S*1000, native_windows_checked=len(names),
        exhaustive_knapsack_fixtures=81, linux_c8_cpu_products_s={r["case"]:r["winner_rank_products_per_s"] for r in cpu["steps"]},
        schedules={}, scope="Frozen Q8 routes for four users with native 426-slot transitions. "
        "Every CPU-owned expert bypasses all retained slots. All its selected ranks execute "
        "on the CPU and each FP32 output row is charged to H2D. Per-step bounds enforce each deadline. "
        "Horizon bounds allow work to move across steps, giving an optimistic requirement for average throughput. "
        "Assumes negligible input download, routing, GPU math and handoff costs. Rates are bandwidth scenarios. "
        "Previously measured Linux C8 CPU rates are context only.")
    for mode, commit in commits.items():
        decayed = mode == "decayed"
        classified, sources = native(repo, commit, routes, prices, caps, decayed)
        assert sources["decode_slots.rs"] == prior["production_source_sha256"]["decode_slots.rs"]
        if decayed:
            assert sources == prior["production_source_sha256"]
        observed_cpu = result["linux_c8_cpu_products_s"].values()
        cpu_rates = {"slowest_linux_case": min(observed_cpu), "fastest_linux_case": max(observed_cpu)}
        cases = analyze_schedule(names, routes, prices, classified, prior, decayed, rate_map, cpu_rates)
        result["schedules"][mode] = dict(source_sha256=sources, classified_routes_sha256=hashlib.sha256(classified.tobytes()).hexdigest(),
                                         cases=cases)
    output.write_text(json.dumps(result, indent=2)+"\n")


def analyze_schedule(names, routes, prices, classified, prior, decayed, rate_map, cpu_rates):
    cases = {}
    for wi, name in enumerate(names):
        uploaded = np.zeros((63,48), np.int64)
        fills = np.zeros_like(uploaded)
        rows = []
        horizon_products = Counter()
        for step, (picks, states) in enumerate(zip(routes[wi], classified[wi], strict=True)):
            eligible = Counter()
            for layer in range(48):
                ids, indexes, inverse, counts = np.unique(picks[layer], return_index=True, return_inverse=True, return_counts=True)
                classes = states[layer,indexes]
                np.testing.assert_array_equal(classes[inverse], states[layer])
                sizes = prices[layer,ids]
                uploaded[step,layer] = sizes[classes >= 2].sum()
                fills[step,layer] = sizes[classes == 2].sum()
                if step >= 33:
                    eligible.update((int(s), int(n)) for s,n in zip(sizes[classes == 3], counts[classes == 3], strict=True))
            if step >= 33:
                horizon_products.update(eligible)
                savings = max_savings(eligible)
                gross = int(uploaded[step].sum())
                rates = {}
                for label, rate in rate_map.items():
                    limit = int(rate * 1e9 * STEP_S)
                    n = int(np.searchsorted(savings, gross - limit))
                    rates[label] = n if n < len(savings) else None
                rows.append(dict(position=step+1, gpu_weight_bytes=gross, retained_fill_bytes=int(fills[step].sum()),
                    eligible_rank_products=len(savings)-1, min_possible_h2d_bytes=gross-int(savings[-1]),
                    minimum_cpu_products_for_100=rates))
        ref = prior["cases"][name]
        prefix = "decayed" if decayed else "native"
        if not decayed:
            assert uploaded.sum(axis=0).tolist() == ref["native_full_by_layer"]
        assert int(uploaded.sum()) == ref[prefix+"_full"] and int(uploaded[33:].sum()) == ref[prefix+"_late"]
        assert int(fills[33:].sum()) == ref[prefix+"_late_slot_fills"]
        # Aggregate throughput can tolerate unequal per-step times. Solve the joint byte budget as well.
        horizon = max_savings(horizon_products)
        per_step = {}
        aggregate = {}
        for label in rate_map:
            vals = [r["minimum_cpu_products_for_100"][label] for r in rows]
            possible = [v for v in vals if v is not None]
            per_step[label] = dict(feasible_individual_steps=len(possible),
                median_min_products=median(possible) if possible else None,
                mean_min_products_on_feasible_steps=mean(possible) if possible else None)
            total_time = len(rows) * STEP_S
            limit = int(rate_map[label]*1e9*total_time)
            n = int(np.searchsorted(horizon, ref[prefix+"_late"] - limit))
            aggregate[label] = dict(total_min_products=n if n<len(horizon) else None,
                minimum_cpu_products_per_second=n/total_time if n<len(horizon) else None,
                lowest_possible_GB_per_step=(ref[prefix+"_late"]-int(horizon[-1]))/len(rows)/1e9)
            link = rate_map[label] * 1e9
            dma_seconds = (ref[prefix+"_late"] - horizon) / link
            joint = {}
            for case, cpu_rate in cpu_rates.items():
                durations = np.maximum(dma_seconds, np.arange(len(horizon)) / cpu_rate)
                best = int(np.argmin(durations))
                joint[case] = dict(cpu_products_s=cpu_rate, cpu_products=int(best), h2d_bytes_saved=int(horizon[best]),
                    perfect_overlap_aggregate_tok_s=4*len(rows)/float(durations[best]),
                    maximum_speedup_over_copy_only=float(durations[0]/durations[best]))
            aggregate[label]["cpu_and_link_oracle"] = joint
        cases[name] = dict(late_steps=rows, per_step_target=per_step, aggregate_target=aggregate,
                           mean_GB_per_step=mean(r["gpu_weight_bytes"] for r in rows)/1e9)
    return cases


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
