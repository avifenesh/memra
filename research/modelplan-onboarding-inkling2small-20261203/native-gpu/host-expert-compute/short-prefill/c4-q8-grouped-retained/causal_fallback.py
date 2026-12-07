"""Price packing residual pageable experts into a bounded, reusable host mirror."""

from collections import Counter, OrderedDict
from statistics import median


def charged(size):
    return (size + 4095) // 4096 * 4096


def prefix_set(prefix, prices, capacity):
    visits = Counter()
    recent = {}
    for step, experts in enumerate(prefix):
        visits.update(experts)
        recent.update((expert, step) for expert in experts)
    selected = set()
    for expert in sorted(visits, key=lambda e: (-visits[e], -recent[e], e)):
        charge = charged(int(prices[expert]))
        if charge <= capacity:
            capacity -= charge
            selected.add(expert)
    return selected


def simulate(steps, prices, capacity, mode, split=33):
    allowed = prefix_set(steps[:split], prices, capacity) if mode == "fixed_prefix" else None
    visits = Counter()
    cache = OrderedDict()
    used = peak = 0
    results = []
    for position, experts in enumerate(steps):
        assert len(experts) == len(set(experts))
        packed = hits = bypass = evicted = 0
        for expert in experts:
            size = int(prices[expert])
            charge = charged(size)
            assert size > 0
            if expert in cache:
                cache.move_to_end(expert)
                hits += size
            else:
                admit = (position >= split and expert in allowed) if allowed is not None else (
                    mode == "first_visit_lru" or visits[expert] > 0
                )
                if charge <= capacity and admit:
                    while used + charge > capacity:
                        _, released = cache.popitem(last=False)
                        used -= released
                        evicted += released
                    cache[expert] = charge
                    used += charge
                    packed += size
                else:
                    bypass += size
            visits[expert] += 1
        peak = max(peak, used)
        assert 0 <= used <= capacity and packed + hits + bypass == sum(int(prices[e]) for e in experts)
        results.append((packed, hits, bypass, evicted))
    assert sum(cache.values()) == used and (allowed is None or all(r[3] == 0 for r in results))
    return results, peak


def summarize(rows, costs):
    packed, hits, bypass, evictions = map(sum, zip(*rows, strict=True))
    total = packed + hits + bypass
    return dict(
        pageable_payload_GB=total / 1e9, newly_packed_GB=packed / 1e9,
        reused_packed_GB=hits / 1e9, charged_evictions_GiB=evictions / 2**30,
        fraction_delivered_from_mirror=(packed + hits) / total if total else 0,
        fraction_delivered_from_prior_pack=hits / total if total else 0,
        net_serial_savings_ms_per_step={
            case: ((packed + hits) * dma_ms_per_byte - packed * pack_ms_per_byte) / len(rows)
            for case, (dma_ms_per_byte, pack_ms_per_byte) in costs.items()
        },
    )


def check():
    prices = [4096, 3000, 4100, 4096]
    steps = [[0, 1], [0], [1, 2], [1, 2], [0, 1]]
    assert prefix_set(steps[:2], prices, 4096) == {0}
    rows, peak = simulate(steps, prices, 8192, "first_visit_lru", split=2)
    assert rows[1] == (0, 4096, 0, 0) and rows[2] == (4100, 3000, 0, 8192)
    assert peak == 8192
    rows, _ = simulate(steps, prices, 4096, "second_visit_lru", split=2)
    assert rows[0] == (0, 0, 7096, 0) and rows[1] == (4096, 0, 0, 0)
    rows, _ = simulate(steps, prices, 8192, "fixed_prefix", split=2)
    assert rows[:2] == [(0, 0, 7096, 0), (0, 0, 4096, 0)]
    assert rows[2] == (3000, 0, 4100, 0) and rows[3] == (0, 3000, 4100, 0)
    zero, peak = simulate(steps, prices, 0, "first_visit_lru", split=2)
    assert peak == 0 and all(r[0] == r[1] == 0 for r in zero)
    changed = steps[:2] + [[3]] * 3
    assert simulate(changed, prices, 8192, "second_visit_lru", split=2)[0][:2] == simulate(
        steps, prices, 8192, "second_visit_lru", split=2
    )[0][:2]


def analyze(cases, prices, pageable, pinned):
    check()
    dma = [(s["pageable_copy_ms"] - s["copy_ms_if_delivered_at_pinned_rate"]) / s["pageable_bytes"]
           for s in pageable["steps"]]
    pack = [s["pinned_retained_prepare_ns"] / (1e6 * s["pinned_retained_bytes"])
            for s in pinned["retained_transfer_counters"]["pinned"]]
    costs = dict(conservative=(min(dma), max(pack)), favorable=(max(dma), min(pack)))
    policies = {}
    for gib in (1, 4, 8):
        for mode in ("fixed_prefix", "first_visit_lru", "second_visit_lru"):
            by_case = {}
            for name, steps in cases.items():
                rows, peak = simulate(steps, prices, gib << 30, mode)
                by_case[name] = dict(late=summarize(rows[33:], costs), full=summarize(rows, costs),
                                     peak_charge_GiB=peak / 2**30)
            medians = {}
            for period in ("late", "full"):
                scores = [case[period] for case in by_case.values()]
                medians[period] = {
                    field:median(row[field] for row in scores)
                    for field in scores[0] if field != "net_serial_savings_ms_per_step"
                }
                medians[period]["net_serial_savings_ms_per_step"] = {
                    k:median(r["net_serial_savings_ms_per_step"][k] for r in scores) for k in costs
                }
            policies[f"{mode}_{gib}GiB"] = dict(medians=medians, synchronous=by_case["synchronous"],
                counts_positive_conservative={p:sum(c[p]["net_serial_savings_ms_per_step"]["conservative"] > 0
                                                     for c in by_case.values()) for p in medians})
    return dict(scope="CPU replay on 33 correlated starts of four held-out Q8 routes, each with an empty model decode cache and host mirror. Prefix-only selection sees the first 33 grants, lazily packs on its next use, and never evicts. LRU modes see only completed or current expert requests and pack on first or second lifetime visit. All methods charge the entire first pack and round each allocation to a 4 KiB page. Estimates substitute observed DMA and packing rates, assume serialized preparation, and omit arena allocation, fragmentation beyond rounding, event waits, dispatch and overlap. They describe potential savings and can be negative.",
                DMA_saved_ms_per_GB=[v * 1e9 for v in dma], host_pack_ms_per_GB=[v * 1e9 for v in pack],
                serving_trace_residual_bytes=[s["residual_expert_bytes"] for s in pageable["steps"]],
                synchronous_replay_residual_bytes_at_trace_positions=[
                    sum(int(prices[e]) for e in cases["synchronous"][s["position"]-1]) for s in pageable["steps"]],
                case_count=len(cases), simulated_steps_per_case=len(cases["synchronous"]), policies=policies)


def retained_only_opportunity(routes, states, flags, prices, names):
    import numpy as np
    cases = {}
    for case, name in enumerate(names):
        ids, classes = routes[case, 33:], states[case, 33:]
        physical = np.take_along_axis(prices[None, :, :], ids, axis=2)
        first = np.ones_like(classes, dtype=bool)
        for rank in range(1, ids.shape[-1]):
            first[:, :, rank] = (ids[:, :, :rank] != ids[:, :, rank:rank+1]).all(axis=-1)
        retained = ((classes == 2) * first * physical).sum(axis=2)
        temporary = ((classes == 3) * first * physical).sum(axis=2)
        ready = (classes < 2).sum(axis=2)
        split = (temporary == 0) & (retained > 0) & (ready > 0)
        assert (flags[case,33:][split] == 0).all()
        fallback = retained * ((flags[case,33:] & 2) == 0) + temporary * ((flags[case,33:] & 1) == 0)
        candidates = int(split.sum())
        assert candidates and int(retained[split].sum()) <= int(fallback.sum())
        cases[name] = dict(fraction_of_pageable_bytes=float(retained[split].sum()/fallback.sum()),
            candidate_layers_per_grant=candidates / len(ids), eligible_GB_per_grant=float(retained[split].sum()/len(ids)/1e9),
            mean_resident_ranks_before_arrival=float(ready[split].mean()),
            median_resident_ranks_before_arrival=float(np.median(ready[split])),
            per_grant_residual_bytes=fallback.sum(axis=1).tolist())
    summary = {k:median(c[k] for c in cases.values()) for k in cases["synchronous"] if k != "per_grant_residual_bytes"}
    return dict(medians=summary, synchronous=cases["synchronous"], per_grant_total={k:v["per_grant_residual_bytes"] for k,v in cases.items()},
        scope="Layers with retained misses, at least one resident or cached rank and zero temporary upload. The native planner returns a single wave with no upload bank. Splitting off resident work adds one expert wave per eligible layer; the estimate is bytes eligible for rescheduling and does not credit a saved transfer.")
