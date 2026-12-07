"""Replay native C4 banks and price mixed registered DMA on the fixed 32 GiB map."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import chain
from pathlib import Path
import json
import runpy
import shutil
import struct
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
BASE = SHORT / "kv-c4-k8v5"
NAMES = [
    "temporary_bytes",
    "selected_bytes",
    "direct_bytes",
    "banks",
    "mixed_banks",
    "staged_only_banks",
    "direct_only_banks",
    "serial_copies",
    "reordered_min_copies",
]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def native_banks(routes, prices, slots, capacity, fixture, state_hash):
    source = SHORT / "c1-q8-expert-residency/native"
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for path in [
            source / "expert_waves.rs",
            source / "decode_slots.rs",
            source / "decode_visits.rs",
            SHORT / "c4-q8-sharding/misses.rs",
            HERE / "bank_uploads.rs",
        ]:
            if path.parent != HERE:
                assert sha(path) == fixture["source_sha256"][path.name]
            shutil.copyfile(path, work / path.name)
        for key, array in [("routes", routes), ("prices", prices), ("slots", slots)]:
            array.astype("<u4").tofile(work / key)
        for program, arguments in [
            ("misses", ["routes", "prices", "slots", "states"]),
            ("bank_uploads", ["routes", "states", "prices", str(capacity), "banks"]),
        ]:
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    "--cfg",
                    "decayed",
                    "-A",
                    "dead_code",
                    "-O",
                    program + ".rs",
                    "-o",
                    program,
                ],
                cwd=work,
                check=True,
            )
            subprocess.run(["./" + program, *arguments], cwd=work, check=True)
        assert sha(work / "states") == state_hash
        return (work / "banks").read_bytes()


def source_regions(raw, disk, page, tier):
    experts = set(tier["selected_experts"])
    assert not experts.intersection(disk)
    regions = defaultdict(list)
    rounded = (
        (int(f), int(a) // page * page, ((int(b) + page - 1) // page) * page)
        for i in experts
        for f, a, b in raw[i]
    )
    for file, start, end in sorted(rounded):
        group = regions[file]
        if group and group[-1][1] >= start:
            group[-1][1] = max(group[-1][1], end)
        else:
            group.append([start, end])
    assert sum(len(r) for r in regions.values()) == tier["registration_calls"]
    assert sum(b - a for r in regions.values() for a, b in r) == tier["locked_bytes"]
    payload = []
    for i, runs in enumerate(raw):
        spans = [(int(f), int(a), int(b - a)) for f, a, b in runs]
        # An overlay expert is a contiguous payload in a distinct unregistered mapping.
        payload.append([(-1, 0, sum(n for _, _, n in spans))] if i in disk else spans)
    return experts, regions, payload


def measure(banks, prices, selected, regions, spans, cases):
    command_plan = runpy.run_path(
        str(SHORT / "retained-transfer/divergence/mixed_commands.py")
    )["commands"]
    prices = prices.ravel().tolist()

    @lru_cache(maxsize=65536)
    def profile(layer, ids):
        experts = [layer * 384 + i for i in ids]
        assert len(set(experts)) == len(experts)
        ranges = list(chain.from_iterable(spans[e] for e in experts))
        staged, commands = command_plan(ranges, regions)
        wire = sum(n for _, _, _, n in commands)
        assert wire == sum(prices[e] for e in experts)
        direct = wire - sum(n for _, _, n in staged)
        selected_bytes = sum(prices[e] for e in experts if e in selected)
        assert selected_bytes <= direct <= wire
        # A freely permuted destination bank could merge all staging and adjacent
        # registered addresses. This counts the optimistic minimum for the same sources.
        runs = sorted((f, a, a + n) for f, a, _, n in commands if f is not None)
        min_copies = bool(staged) + len(runs)
        for (f, _, end), (next_f, start, _) in zip(runs, runs[1:]):
            if f == next_f:
                assert end <= start
                if end == start:
                    min_copies -= 1
        assert 1 <= min_copies <= len(commands)
        return (
            wire,
            selected_bytes,
            direct,
            1,
            0 < direct < wire,
            direct == 0,
            direct == wire,
            len(commands),
            min_copies,
        )

    counts = np.zeros((cases, 63, len(NAMES)), dtype=np.int64)
    cursor = 0
    for case in range(cases):
        for grant in range(63):
            for layer in range(48):
                number = banks[cursor]
                cursor += 1
                for _ in range(number):
                    length = banks[cursor]
                    cursor += 1
                    ids = struct.unpack_from(f"<{length}H", banks, cursor)
                    cursor += length * 2
                    counts[case, grant] += profile(layer, ids)
    assert cursor == len(banks)
    assert np.array_equal(counts[:, :, 3], counts[:, :, 4:7].sum(axis=2))
    return counts


def run():
    fixture_path = SHORT / "c4-q8-host-packs/route-fixture-check.json"
    fixture = read(fixture_path)
    ledger_path = SHORT / "c4-q8-sharding/frontier.json"
    ledger = read(ledger_path)
    reg_path = HERE / "registration-map.json"
    reg = read(reg_path)
    calib_path = HERE / "calibration.json"
    calib = read(calib_path)
    assert (
        calib["map_sha256"] == sha(reg_path)
        and reg["checkpoint"] == fixture["checkpoint"] == calib["checkpoint"]
    )
    inp = BASE / "cache-retention/c4-retention-routes.npz"
    assert sha(inp) == fixture["fixture_sha256"] == calib["inputs"][inp.name]
    with np.load(inp, allow_pickle=False) as z:
        routes = (
            z["rows"][z["indexes"]].transpose(0, 1, 3, 2, 4).reshape(-1, 63, 48, 32)
        )
        prices, slots, names = z["host_bytes"], z["slots"], z["names"].tolist()
    assert (
        sha256(prices.astype("<u4").tobytes()).hexdigest()
        == reg["candidate_sizes_sha256"]
    )
    config_path = BASE / "kv-serving.json"
    assert sha(config_path) == ledger["input_sha256"][config_path.name]
    capacity = read(config_path)["arms"]["q8"]["ready"]["shared_expert_upload_bytes"]
    bank_data = native_banks(
        routes,
        prices,
        slots,
        capacity,
        fixture,
        ledger["schedules"]["decayed"]["classified_routes_sha256"],
    )
    geometry = BASE / "extent-backing/expert-ranges.npz"
    whole_path = BASE / "extent-backing/whole.json"
    whole = read(whole_path)
    assert (
        sha(geometry) == whole["geometry_sha256"] == calib["inputs"][geometry.name]
        and whole["checkpoint"] == reg["checkpoint"]
    )
    with np.load(geometry, allow_pickle=False) as g:
        selected, regions, payload = source_regions(
            g["runs"].reshape(-1, 2, 3),
            {l * 384 + e for l, e in whole["disk_backed_experts"]},
            reg["page_bytes"],
            reg["maps"]["32"],
        )
    counts = measure(bank_data, prices, selected, regions, payload, len(names))
    sync = names.index("synchronous")
    assert counts[sync, :, 0].tolist() == [
        r["fixture_bytes"]["gathered_upload_bytes"] for r in fixture["grant_comparison"]
    ]
    late = counts[:, -30:].mean(axis=1)
    shares = late[:, 1] / late[:, 0]
    prior = calib["tiers"]["32"]
    for actual, key in [
        (shares.min(), "heldout_min_fraction"),
        (np.median(shares), "heldout_median_fraction"),
        (shares.max(), "heldout_max_fraction"),
        (shares[sync], "synchronous_fraction"),
    ]:
        assert abs(actual - prior[key]) < 1e-12
    transport_path = SHORT / "transport/report.json"
    transport = read(transport_path)
    assert (
        transport["package_sha256"]
        == read(SHORT / "transport/job.json")["package_sha256"]
        and transport["verified_rows"] == 180
    )
    cost = (
        transport["arms"]["registered-16"]["median_submit_ms"]
        - transport["arms"]["registered-8"]["median_submit_ms"]
    ) / 8
    assert cost > 0 and "RTX PRO 6000" in transport["probe"]["device"]
    packing_path = HERE / "exposed.json"
    packing = read(packing_path)
    live_path = SHORT / "c4-q8-joint-resident/c4-joint-resident.json"
    assert sha(live_path) == packing["report_sha256"]
    live = read(live_path)
    assert live["checkpoint"] == reg["checkpoint"]
    gather_rates = [
        r["temporary_GB"] * 1000 / r["prepare_ms"] for r in packing["late_orders"]
    ]
    observed_api_us = [
        1000 * a["wall_ns"] / 1e6 / a["calls"]
        for s in live["activity"]["steps"]
        if s["arm"] == "resident_first"
        for a in s["driver_apis"]
        if a["thread"] == "main" and a["api"] == "cuMemcpyHtoDAsync_v2"
    ]
    assert len(observed_api_us) == len(gather_rates) == 2
    rows = {}
    for name, v in zip(names, late.tolist(), strict=True):
        wire, _, direct, banks, mixed, _, _, calls, reordered = v
        rows[name] = {
            **dict(zip(NAMES, v, strict=True)),
            "direct_fraction": direct / wire,
            "mixed_bank_fraction": mixed / banks,
            "incremental_submit_ms": (calls - banks) * cost,
            "optimistic_reordering_submit_ms_saved": (calls - reordered) * cost,
            "avoided_host_pack_ms_by_order": [direct / 1e6 / r for r in gather_rates],
            "incremental_submit_ms_at_live_all_htod_api_means": [
                (calls - banks) * us / 1000 for us in observed_api_us
            ],
        }
    ranges = {
        key: dict(min=min(values), median=float(np.median(values)), max=max(values))
        for key in [
            "direct_fraction",
            "direct_bytes",
            "banks",
            "serial_copies",
            "mixed_bank_fraction",
            "incremental_submit_ms",
            "optimistic_reordering_submit_ms_saved",
        ]
        for values in [[r[key] for r in rows.values()]]
    }
    return dict(
        checkpoint=reg["checkpoint"],
        registered_GiB=32,
        heldout_conversations=4,
        scheduler_offsets=len(names),
        late_grants_per_offset=30,
        synchronous_grants_verified=63,
        region_count=reg["maps"]["32"]["registration_calls"],
        registered_bytes=reg["maps"]["32"]["locked_bytes"],
        bank_plan_sha256=sha256(bank_data).hexdigest(),
        registered_incremental_command_us=cost * 1000,
        live_all_HtoD_host_API_mean_us=observed_api_us,
        qualified_cpu_gather_GB_s=gather_rates,
        sources={
            p.name: sha(p)
            for p in [
                inp,
                fixture_path,
                ledger_path,
                reg_path,
                calib_path,
                geometry,
                whole_path,
                config_path,
                transport_path,
                packing_path,
                live_path,
                HERE / "bank_uploads.rs",
                SHORT / "retained-transfer/divergence/mixed_commands.py",
            ]
        },
        per_offset_range=ranges,
        cases=rows,
        scope="Offline replay of the actual temporary-bank planner on four archived token trajectories at 33 correlated offsets. Serial ranges preserve the native upload order. Transfer bytes are unchanged. Per-command host submission sensitivity comes from 8 versus 16 copies on the sponsor, and live HtoD API means include other transfers and waits. The proportional CPU packing estimate includes work that may already overlap the GPU. A reordered destination is an optimistic copy-count bound and has no serving or quality measurement. The current winner generated different routes.",
    )


if __name__ == "__main__":
    result = run()
    target = HERE / "bank-transfers.json"
    pending = target.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(target)
    print(json.dumps(result["cases"]["synchronous"], indent=2))
