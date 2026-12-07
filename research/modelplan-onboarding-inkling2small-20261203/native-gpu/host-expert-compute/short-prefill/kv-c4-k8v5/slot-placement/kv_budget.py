"""Price Memra's KV lending tiers and restore short-context expert capacity within the Q8 budget."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def rounded(n, page):
    return (n + page - 1) // page * page


def ladder(base, tiers, widths, page):
    previous = base
    charge = 0
    result = [(0, base)]
    for tier in tiers:
        assert np.all(tier >= previous)
        payload = int((tier - previous) @ widths)
        assert payload > 0
        charge += rounded(payload, page)
        result.append((charge, tier))
        previous = tier
    return result


def spare(total, key, value, cap, end, page):
    # There are eight global layers. Each owns independent K and V planes for session zero.
    strides = (32 * key, 32 * value)
    assert sum(s * cap for s in strides) * 8 == total
    return 8 * sum(max(0, rounded(cap * s, page) - (rounded(end * s, page) + 2 * page)) for s in strides)


def calculate(policy, placement, fit, fixture, measurement, page):
    assert measurement["session_contexts"] == [262144, 820, 820, 820]
    assert fit["stock_policy_sha256"] == hashlib.sha256(policy.read_bytes()).hexdigest()
    stock = read(policy)
    with np.load(fixture, allow_pickle=False) as f:
        widths = f["host_bytes"].max(axis=1).astype(np.int64)
        caps = f["slots"].astype(np.int64)
    base = np.array(stock["decode_cache_slots"])
    tiers = np.array(stock["borrowed_decode_cache_slots"])
    assert np.array_equal(base, fit["base_slots"]) and np.array_equal(tiers[-1], caps)
    assert np.array_equal(np.diff(np.vstack([base, *tiers]), axis=0) @ widths, fit["tier_increment_bytes"])
    original = ladder(base, tiers, widths, page)
    cap = measurement["session_contexts"][0]
    totals = {k: v["cap_global_kv_bytes"] for k, v in measurement["arms"].items()}
    saved = totals["q8"] - totals["k8v5"]

    def available(arm, position):
        return spare(totals[arm], 34, 34 if arm == "q8" else 22, cap, position, page)

    def eligible(plan, arm, position):
        possible = available(arm, position)
        return next((charge, counts) for charge, counts in reversed(plan) if charge <= possible)

    # Promote slots in the original tier order, taking one increment per layer per pass.
    # Stop as soon as the original short-context ceiling becomes available at the largest peer cap.
    promoted = base.copy()
    candidate_tiers = None
    for tier_index, tier in enumerate(tiers):
        while np.any(promoted < tier):
            for layer in np.flatnonzero(promoted < tier):
                promoted[layer] += 1
                remaining = tiers[tier_index + int(np.array_equal(tier, promoted)) :]
                plan = ladder(promoted, remaining, widths, page)
                if np.array_equal(eligible(plan, "k8v5", 820)[1], caps):
                    candidate_tiers = remaining
                    break
            if candidate_tiers is not None:
                break
        if candidate_tiers is not None:
            break
    assert candidate_tiers is not None
    proposed = ladder(promoted, candidate_tiers, widths, page)
    addition = int((promoted - base) @ widths)
    # Charge an entire extra physical page of rounding for every changed layer.
    allocation_bound = addition + int(np.count_nonzero(promoted - base)) * (page - 1)
    assert 0 < allocation_bound <= saved
    assert placement["base_decode_slot_counts"] == base.tolist()
    assert placement["base_decode_slot_bytes"] == int(base @ widths)
    assert placement["device_resident_ids"] == stock["device_resident_ids"]
    replacement = dict(
        stock, decode_cache_slots=promoted.tolist(), borrowed_decode_cache_slots=candidate_tiers.tolist()
    )
    budget = rounded(placement["budget"] + addition, 1 << 20)
    assert budget - placement["budget"] <= saved
    configurations = {}
    for name, arm, plan in (
        ("q8", "q8", original),
        ("k8v5", "k8v5", original),
        ("restored_k8v5", "k8v5", proposed),
    ):
        configurations[name] = {
            str(p): dict(
                lendable_bytes=available(arm, p),
                eligible_slots=int(eligible(plan, arm, p)[1].sum()),
                borrowed_bytes=eligible(plan, arm, p)[0],
            )
            for p in (1, 820, 8192, 32768, 65536, 131072, 196608, 262144)
        }
    assert (
        configurations["q8"]["820"]["eligible_slots"]
        == configurations["restored_k8v5"]["820"]["eligible_slots"]
    )
    return replacement, dict(
        checkpoint=measurement["checkpoint"],
        policy_sha256=fit["stock_policy_sha256"],
        page_bytes=page,
        global_kv_savings_bytes=saved,
        added_base_payload_bytes=addition,
        extra_base_charge_upper_bound=allocation_bound,
        remaining_global_savings_under_bound=saved - allocation_bound,
        stock_base_slots=int(base.sum()),
        proposed_base_slots=int(promoted.sum()),
        changed_layers=int(np.count_nonzero(promoted - base)),
        native_expert_budget_bytes=budget,
        unchanged_fixed_experts=sum(map(len, stock["device_resident_ids"])),
        unchanged_bank_bytes=placement["shared_top8_upload_bytes"],
        stock_tier_physical_bytes=[n for n, _ in original],
        proposed_tier_physical_bytes=[n for n, _ in proposed],
        fresh_monotonic_context=configurations,
        scope="Native tier admission ceiling for session zero growing monotonically, with the checkpoint and measured CUDA page geometry. "
        "Prior high-water marks or unsuccessful physical allocation can reduce the realized tier. Per-layer rounding is conservative. "
        "A full context fill and end-to-end performance of the proposed placement require separate verification.",
    )


if __name__ == "__main__":
    policy, placement, fit, fixture, measurement, page_query, out = map(Path, sys.argv[1:])
    gpu = read(page_query)
    result = read(measurement)
    assert gpu["device_uuid"] in result["gpu"]
    candidate, evidence = calculate(
        policy, read(placement), read(fit), fixture, result, gpu["minimum_granularity_bytes"]
    )
    out.mkdir(exist_ok=True)
    path = out / "policy.json"
    path.write_text(json.dumps(candidate, indent=2) + "\n")
    evidence["candidate_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "budget.json").write_text(json.dumps(evidence, indent=2) + "\n")
