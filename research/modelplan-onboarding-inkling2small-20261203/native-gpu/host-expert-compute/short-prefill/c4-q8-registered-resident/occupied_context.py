"""Price Q8 cache reads and expert-tier reclamation at occupied context lengths."""

from functools import lru_cache
from pathlib import Path
from statistics import median
import json
import runpy

import numpy as np

from bandwidth_target import (
    SHORT,
    ROOT,
    HERE,
    sizes,
    price,
    warm_miss_counts,
    digest,
    read,
)


def histories(rows):
    return [[set(r.tolist()) for r in rows[:, l]] for l in range(48)]


def summarize(rows):
    return {
        k: {
            "min": min(r[k] for r in rows),
            "median": median(r[k] for r in rows),
            "max": max(r[k] for r in rows),
        }
        for k in rows[0]
    }


def run():
    base = SHORT / "kv-c4-k8v5"
    lending = base / "slot-placement"
    helpers = runpy.run_path(str(lending / "kv_budget.py"))
    target_path = HERE / "bandwidth-target.json"
    target = read(target_path)
    for key, expected in target["inputs"].items():
        assert digest(ROOT / key) == expected
    hdr = ROOT / "pure-mel-q8/pure-mel-q8-package/header-bundle"
    config = read(hdr / "config.json")["text_config"]
    full, dense, head, _ = sizes(
        hdr,
        read(SHORT / "c4-shard-backing/control/range-ledger.json"),
        read(ROOT / "mel-native-dense-blocks/all.json"),
        config["unpadded_vocab_size"],
    )
    widths = full[:, 0]
    assert np.all(full == widths[:, None])
    vram = target["device_stream_read_GB_s"]
    link = target["registered_host_copy_GB_s"]
    serving_path = base / "kv-serving.json"
    ready = read(serving_path)["arms"]["q8"]["ready"]
    capacities = ready["session_contexts"]
    assert capacities == [262144, 820, 820, 820]
    assert (
        ready["window_kv_format"] == ready["full_kv_format"] == "q8_group32_f16_scale"
    )
    proof_path = lending / "restored/budget.json"
    proof = read(proof_path)
    page_path = lending / "rtx-vmm.json"
    page = read(page_path)["minimum_granularity_bytes"]
    assert page == proof["page_bytes"]
    scores = ready["attention_workspace_bytes"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    dim = config["head_dim"]
    window = config["sliding_window_size"]
    local = np.isin(np.arange(48), config["local_layer_ids"])
    assert (heads, kv_heads, dim, window, int(local.sum())) == (48, 8, 128, 1024, 40)
    assert (
        config["swa_num_attention_heads"],
        config["swa_num_key_value_heads"],
        config["swa_head_dim"],
    ) == (heads, kv_heads, dim)
    assert kv_heads * dim % 32 == 0
    row_bytes = 2 * (kv_heads * dim // 32) * 34
    assert row_bytes * int((~local).sum()) * capacities[0] == ready["full_kv_bytes"]
    assert scores == 8 * heads * capacities[0]
    patch_path = SHORT / "ragged-attention/serving/native.patch"
    patch = patch_path.read_text()
    assert (
        "used.checked_add(live.checked_mul(HEADS)?)?" in patch
        and "used > scratch_words" in patch
    )
    paths = {
        "qualified_426_slots": SHORT
        / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json",
        "expanded_765_slots": SHORT
        / "c4-q8-adaptive-residency/static/mean_4GiB-policy.json",
        "trial_680_donors_1106_slots": SHORT
        / "c4-q8-residency-frontier/disk/expert-policy.json",
    }
    assert (
        digest(paths["qualified_426_slots"])
        == read(serving_path)["policy_sha256"]
        == proof["policy_sha256"]
    )
    layouts = {}
    for label, path in paths.items():
        p = read(path)
        slots = helpers["ladder"](
            np.array(p["decode_cache_slots"]),
            np.array(p["borrowed_decode_cache_slots"]),
            widths,
            page,
        )
        assert [n for n, _ in slots] == proof["stock_tier_physical_bytes"]
        layouts[label] = (list(map(set, p["device_resident_ids"])), slots)
    fixture = base / "cache-retention/c4-retention-routes.npz"
    with np.load(fixture, allow_pickle=False) as z:
        names = z["names"].tolist()
        row = z["rows"][z["indexes"]].transpose(0, 1, 3, 2, 4)
        joint = {
            name: histories(x.reshape(63, 48, 32)[-30:])
            for name, x in zip(names, row, strict=True)
        }
        paired = row[names.index("synchronous")]
        solo = {f"slot_{s}": histories(paired[-30:, :, s, :]) for s in range(4)}
    scenarios = {1: solo, 4: joint}

    @lru_cache(maxsize=None)
    def misses(users, case, label, tier):
        sets = scenarios[users][case]
        fixed, ladder = layouts[label]
        caps = ladder[tier][1]
        return np.array(
            [
                np.array(
                    warm_miss_counts([ids - fixed[l] for ids in path], int(caps[l]))
                )
                * widths[l]
                for l, path in enumerate(sets)
            ]
        ).T

    expert = {
        u: {
            name: np.array(
                [[len(ids) * widths[l] for ids in path] for l, path in enumerate(sets)]
            ).T
            for name, sets in cases.items()
        }
        for u, cases in scenarios.items()
    }
    contexts = {}
    for depth in [256, 32768, 65536, 131072, 262144]:
        for users in [1, 4]:
            occupied = [depth] + [min(depth, p) for p in capacities[1:users]]
            # Each distinct packed K and V word is read once across six grouped query heads.
            counts = np.array(
                [
                    sum(min(x, window) for x in occupied) if is_local else sum(occupied)
                    for is_local in local
                ]
            )
            kv = counts * row_bytes
            free = helpers["spare"](
                ready["full_kv_bytes"], 34, 34, capacities[0], depth, page
            )
            row = dict(
                occupied_positions=occupied,
                full_layer_score_bytes=max(counts) * heads * 8,
                window_layer_score_bytes=min(counts) * heads * 8,
                full_layer_joint_scratch_fits=bool(max(counts) * heads * 8 <= scores),
                local_layer_joint_scratch_fits=bool(min(counts) * heads * 8 <= scores),
                kv_read_bytes=int(kv.sum()),
                one_pass_kv_read_ms=float(kv.sum() / vram / 1e6),
                qk_and_value_flops=int(4 * heads * dim * counts.sum()),
                lendable_bytes=free,
                layouts={},
            )
            for label, (_, ladder) in layouts.items():
                eligible = max(
                    i for i, (charge, _) in enumerate(ladder) if charge <= free
                )
                charge, slots = ladder[eligible]
                results = []
                if (
                    label == "qualified_426_slots"
                    and str(depth) in proof["fresh_monotonic_context"]["q8"]
                ):
                    assert proof["fresh_monotonic_context"]["q8"][str(depth)] == dict(
                        lendable_bytes=free,
                        eligible_slots=int(slots.sum()),
                        borrowed_bytes=charge,
                    )
                previous = {r["scenario"]: r for r in target["four_scenarios"][label]}
                for case in scenarios[users]:
                    host = misses(users, case, label, eligible)
                    select = expert[users][case]
                    forecast = price(
                        dense + kv, head["upper_bytes"], select, host, vram, link
                    )
                    if users == 4 and depth == 256:
                        old = price(
                            dense, head["upper_bytes"], select, host, vram, link
                        )
                        assert (
                            abs(
                                old["route_before_transfer_agg_tok_s"]
                                - previous[case]["layer_local_tok_s"]
                            )
                            < 1e-9
                            and abs(
                                host.sum(axis=1).mean() / 1e9
                                - previous[case]["host_GB_per_step"]
                            )
                            < 1e-12
                        )
                    results.append(
                        dict(
                            host_GB=float(host.sum(axis=1).mean() / 1e9),
                            layer_local_tok_s=users
                            * 1000
                            / forecast["route_before_transfer_mean_ms"],
                            cross_layer_tok_s=users
                            * 1000
                            / forecast["overlap_across_layers_mean_ms"],
                        )
                    )
                row["layouts"][label] = dict(
                    mutable_slots=int(slots.sum()),
                    borrowed_physical_bytes=charge,
                    offsets=summarize(results),
                )
            contexts[f"c{users}_{depth}"] = row
    cap = max(capacities)
    full_bytes = sum(capacities) * heads * 8
    extra = full_bytes - scores
    assert extra == sum(capacities[1:]) * heads * 8
    native_path = SHORT / "c4-q8-joint-resident/c4-joint-resident.json"
    live = read(native_path)
    markers = [
        v
        for v in live["activity"]["steps"]
        if v["arm"] == "resident_first" and "native_memory_after_grant" in v
    ]
    assert [s["position"] for s in markers] == [36]
    assert all(
        s["native_memory_after_grant"]["borrowed_decode_bytes"]
        == contexts["c4_256"]["layouts"]["qualified_426_slots"][
            "borrowed_physical_bytes"
        ]
        for s in markers
    )
    return dict(
        checkpoint=target["checkpoint"],
        gpu=target["gpu"],
        sustained_device_GB_s=vram,
        sustained_registered_link_GB_s=link,
        KV_group_bytes=34,
        KV_key_and_value_bytes_per_layer_position=row_bytes,
        full_attention_layers=int((~local).sum()),
        window_attention_layers=int(local.sum()),
        slot_caps=capacities,
        score_workspace_bytes=scores,
        largest_primary_occupancy_with_all_peers_full=cap - sum(capacities[1:]),
        extra_score_bytes_for_all_admitted_positions=extra,
        short_C4_weight_scenarios_reproduced=len(names) * len(layouts),
        sources={
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                target_path,
                serving_path,
                proof_path,
                page_path,
                patch_path,
                native_path,
                lending / "kv_budget.py",
                *paths.values(),
            ]
        },
        contexts=contexts,
        scope="Counterfactual using late four-user routes at 33 correlated offsets, or each of the four synchronized trajectories alone. At each occupied length the native fresh monotonically growing Q8 primary slot determines the maximum lendable expert tier. Cache starts ideally warm with future knowledge. The device reads one copy of each distinct weight and packed KV word per decode step at measured streaming speed, and the host link runs at registered-copy speed. Layer-local results require attention before expert routing. Rates omit computational time, score rereads, cache misses within a kernel, launch costs, host packing and SSD stalls. Deep production routes, end-to-end speed and quality require separate measurement. The 262144-position scenario is the last admissible forward in the primary slot.",
    )


if __name__ == "__main__":
    result = run()
    path = HERE / "occupied-context.json"
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, default=lambda n: n.item()) + "\n")
    pending.replace(path)
    for key, row in result["contexts"].items():
        print(
            key,
            round(row["one_pass_kv_read_ms"], 2),
            [
                (
                    r["mutable_slots"],
                    round(r["offsets"]["layer_local_tok_s"]["median"], 2),
                )
                for r in row["layouts"].values()
            ],
        )
