"""Test whether a previous token predicts the next token's temporary expert uploads."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np


def propose(history, prices, limit, recurring, capacity):
    # Prefer expert ids seen at two earlier steps, then shared across the latest four users.
    recent = history[-1]
    ranked = sorted(recent, key=lambda expert: (
        -sum(expert in previous for previous in history[:-1]), -recent[expert][0], recent[expert][1], expert))
    result = []
    used = 0
    for expert in ranked:
        if recurring and not any(expert in previous for previous in history[:-1]):
            continue
        size = int(prices[expert])
        if used + size <= capacity:
            result.append(expert)
            used += size
        if len(result) == limit:
            break
    return result


def analyze(repo, short, output):
    sys.path.insert(0, str(short / "c4-q8-sharding"))
    from frontier import native, sha
    archive = short / "c4-q8-sharding/frontier.json"
    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    reference = json.loads(archive.read_bytes())
    assert sha(fixture) == reference["input_sha256"][fixture.name]
    with np.load(fixture, allow_pickle=False) as data:
        routes = data["rows"][data["indexes"]].transpose(0, 1, 3, 2, 4).reshape(-1, 63, 48, 32)
        prices, slots, names = data["host_bytes"], data["slots"], data["names"].tolist()
    states, sources = native(repo, reference["commits"]["stock"], routes, prices, slots, False)
    stock = reference["schedules"]["stock"]
    assert routes.shape == states.shape == (33, 63, 48, 32)
    assert sources == stock["source_sha256"] and sha256(states.tobytes()).hexdigest() == stock["classified_routes_sha256"]
    ready = json.loads((short / "kv-c4-k8v5/kv-serving.json").read_bytes())["arms"]["q8"]["ready"]
    capacity = ready["shared_expert_upload_bytes"] // 2
    policies = [(n, recurring) for n in (1, 2, 4) for recurring in (False, True)]
    by_policy = {f"{n}-{'repeat' if recurring else 'recent'}": {} for n, recurring in policies}
    for idx, name in enumerate(names):
        history = [[] for _ in range(48)]
        sums = {key: Counter() for key in by_policy}
        gross = 0
        for step, (picks, classes) in enumerate(zip(routes[idx], states[idx], strict=True)):
            for layer, (ids, kinds) in enumerate(zip(picks, classes, strict=True)):
                transients = {}
                current = {}
                for rank, (expert, kind) in enumerate(zip(ids.tolist(), kinds.tolist(), strict=True)):
                    if expert in current:
                        assert current[expert] == kind
                    current[expert] = kind
                    if kind == 3:
                        count, best = transients.get(expert, (0, 8))
                        transients[expert] = (count + 1, min(best, rank % 8))
                if step >= 33:
                    gross += sum(int(prices[layer, expert]) for expert, kind in current.items() if kind >= 2)
                    for n, recurring in policies:
                        key = f"{n}-{'repeat' if recurring else 'recent'}"
                        ids_to_fetch = propose(history[layer], prices[layer], n, recurring, capacity)
                        for expert in ids_to_fetch:
                            size = int(prices[layer, expert])
                            kind = current.get(expert)
                            outcome = "usable_in_temporary_bank" if kind == 3 else "needed_in_retained_slab" if kind == 2 else "redundant"
                            sums[key][outcome] += size
                            sums[key]["proposed"] += size
                history[layer] = [*history[layer][-2:], transients]
        assert gross == sum(row["gpu_weight_bytes"] for row in stock["cases"][name]["late_steps"])
        for key, counter in sums.items():
            proposed = counter["proposed"]
            usable, retained, extra = (counter[k] for k in ("usable_in_temporary_bank", "needed_in_retained_slab", "redundant"))
            assert usable + retained + extra == proposed
            by_policy[key][name] = dict(proposed_GB=proposed / 30e9, usable_GB=usable / 30e9,
                                        retained_destination_GB=retained / 30e9, redundant_GB=extra / 30e9,
                                        direct_use_precision=(usable / proposed if proposed else None), required_GB=gross / 30e9)
    summary = {}
    for key, rows in by_policy.items():
        summary[key] = {field: median(r[field] for r in rows.values()) for field in rows["synchronous"]}
    output.write_text(json.dumps(dict(checkpoint=reference["checkpoint"], fixture_sha256=sha(fixture),
        classified_routes_sha256=stock["classified_routes_sha256"], scratch_budget_bytes=capacity,
        warm_steps=33, measured_steps=30, cases=by_policy, median_across_offsets=summary,
        scope="Four frozen Q8 trajectories at 33 correlated offsets. Predictions use only this layer's temporary upload decisions from the previous three tokens. A hit changes when a copy could start. A retained-slab destination would need additional placement handling. Redundant bytes increase traffic even with perfect placement. No serving speed or scratch lifetime is measured."),
        indent=2) + "\n")


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
