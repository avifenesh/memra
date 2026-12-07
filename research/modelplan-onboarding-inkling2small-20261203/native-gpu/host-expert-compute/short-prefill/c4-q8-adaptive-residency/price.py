"""Price a byte-bounded, causal loan of resident GPU weights against the original decode cache."""

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
GIB = 1 << 30


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def geometry(headers, ledger, host):
    index = headers / "model.safetensors.index.json"
    assert digest(index) == ledger["publisher_index_sha256"]
    binding = read(index)["weight_map"]
    physical = np.zeros_like(host)
    planes = [[{} for _ in range(384)] for _ in range(48)]
    pattern = re.compile(
        r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w[123])\.(trellis|suh|svh)"
    )
    for shard, oid in ledger["objects"].items():
        raw = (headers / (shard + ".metadata")).read_bytes()
        assert sha256(raw).hexdigest() == oid["metadata_sha256"]
        header = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")])
        for key, obj in header.items():
            match = pattern.fullmatch(key)
            if match is None:
                continue
            layer, expert = map(int, match.groups()[:2])
            role = match.groups()[2:]
            assert role not in planes[layer][expert] and binding[key] == shard
            start, end = obj["data_offsets"]
            planes[layer][expert][role] = (
                obj["dtype"],
                tuple(obj["shape"]),
                end - start,
            )
            physical[layer, expert] += end - start
    assert (physical[host != 0] == host[host != 0]).all() and (physical > 0).all()
    compatible = np.zeros_like(host, dtype=bool)
    for l, row in enumerate(planes):
        assert all(len(bank) == 9 for bank in row)
        cold = np.flatnonzero(host[l])
        if len(cold) and all(row[e] == row[cold[0]] for e in cold):
            compatible[l] = [bank == row[cold[0]] for bank in row]
    return physical, compatible & (host == 0)


def plan(routed, states, host, physical, eligible, budget):
    """Value prospective slots by repeated real misses in the observed prefix; charge prior donor use."""
    visits = np.zeros_like(host, dtype=np.int32)
    misses = np.zeros_like(visits)
    for grant, classes in zip(routed, states, strict=True):
        for layer, (ids, row) in enumerate(zip(grant, classes, strict=True)):
            visits[layer, np.unique(ids)] += 1
            misses[layer, np.unique(ids[row >= 2])] += 1
    candidates = []
    for layer in range(len(host)):
        donors = sorted(
            np.flatnonzero(eligible[layer]), key=lambda e: (visits[layer, e], e)
        )
        reuse = sorted((int(m) - 1 for m in misses[layer] if m > 1), reverse=True)
        for rank, (donor, saved) in enumerate(zip(donors, reuse)):
            value = saved - int(visits[layer, donor])
            if value <= 0:
                break
            candidates.append((-value, rank, layer, donor))
    chosen = np.zeros_like(host, dtype=np.uint8)
    for _, _, layer, donor in sorted(candidates):
        # This is conservative independent per-allocation page charging.
        charge = (int(physical[layer, donor]) + 4095) // 4096 * 4096
        if budget >= charge:
            budget -= charge
            chosen[layer, donor] = 1
    assert not (chosen & ~eligible).any()
    return chosen


def analyze(short, repo, headers, out):
    sys.path.insert(0, str(short / "c4-q8-sharding"))
    from frontier import native

    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    ref = read(short / "c4-q8-sharding/frontier.json")
    original = read(
        short / "kv-c4-k8v5/cache-retention/c4-native-retention-report.json"
    )
    ledger_file = short / "c4-shard-backing/control/range-ledger.json"
    ledger = read(ledger_file)
    serving = read(short / "kv-c4-k8v5/kv-serving.json")
    assert (
        original["fixture_sha256"]
        == digest(fixture)
        == ref["input_sha256"][fixture.name]
    )
    assert (
        original["policy_sha256"] == serving["policy_sha256"]
        and ledger["revision"] == ref["checkpoint"]
    )
    with np.load(fixture, allow_pickle=False) as data:
        routes = (
            data["rows"][data["indexes"]]
            .transpose(0, 1, 3, 2, 4)
            .reshape(-1, 63, 48, 32)
        )
        host, caps, names = data["host_bytes"], data["slots"], data["names"].tolist()
    assert (host == 0).sum() == serving["arms"]["q8"]["ready"]["fixed_experts"]
    full, eligible = geometry(headers, ledger, host)
    commit = ref["commits"]["stock"]
    states, sources = native(repo, commit, routes, host, caps, False)
    expected = ref["schedules"]["stock"]
    assert (
        sources == expected["source_sha256"]
        and sha256(states.tobytes()).hexdigest() == expected["classified_routes_sha256"]
    )
    summary, details = {}, {}
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for name in sources:
            src = subprocess.check_output(
                [
                    "git",
                    "-C",
                    repo,
                    "show",
                    f"{commit}:crates/memra-engine/src/inkling2_gpu/{name}",
                ]
            )
            assert sha256(src).hexdigest() == sources[name]
            (work / name).write_bytes(src)
        (work / "main.rs").write_bytes((HERE / "replay.rs").read_bytes())
        subprocess.run(
            ["rustc", "--edition=2024", "-O", work / "main.rs", "-o", work / "replay"],
            check=True,
        )
        for name, values in (
            ("routes", routes),
            ("host", host),
            ("full", full),
            ("caps", caps),
        ):
            values.astype("<u4").tofile(work / name)

        def run(masks, start):
            masks.tofile(work / "masks")
            subprocess.run(
                [
                    work / "replay",
                    work / "routes",
                    work / "host",
                    work / "full",
                    work / "caps",
                    work / "masks",
                    str(start),
                    work / "traffic",
                ],
                check=True,
            )
            return (
                np.fromfile(work / "traffic", "<u8").reshape(33, 63, 6).astype(np.int64)
            )

        zero = run(np.zeros((33, 48, 384), np.uint8), 16)
        for i, name in enumerate(names):
            assert int(zero[i, :, 0].sum()) == original["cases"][name]["native_full"]
            assert zero[i, 33:, 0].tolist() == [
                s["gpu_weight_bytes"] for s in expected["cases"][name]["late_steps"]
            ]
            assert zero[i, 33:, 1].tolist() == [
                s["retained_fill_bytes"] for s in expected["cases"][name]["late_steps"]
            ]
        assert not zero[:, :, 2:].any()
        for start in (16, 33):
            for gib in (1, 2, 4):
                masks = np.stack(
                    [
                        plan(r[:start], s[:start], host, full, eligible, gib * GIB)
                        for r, s in zip(routes, states, strict=True)
                    ]
                )
                if start == 16 and gib == 4:
                    # Future route mutations cannot change a prefix-only selection.
                    r = routes[0].copy()
                    r[start:] = routes[-1, start:][::-1]
                    assert np.array_equal(
                        masks[0],
                        plan(
                            r[:start],
                            states[0, :start],
                            host,
                            full,
                            eligible,
                            gib * GIB,
                        ),
                    )
                measured = run(masks, start)
                assert (zero[:, :start, :] == measured[:, :start, :]).all()
                cases = {}
                for i, name in enumerate(names):
                    misses, fills, backup, restore, held, donor_misses = measured[i].T
                    charge = int(
                        (
                            masks[i] * ((full.astype(np.int64) + 4095) // 4096 * 4096)
                        ).sum()
                    )
                    assert held[-1] == backup.sum() <= charge <= gib * GIB
                    assert restore[-1] <= held[-1] and (fills <= misses).all()
                    base = zero[i, :, 0]
                    late = int((base[33:] - misses[33:]).sum())
                    all_saved = int((base - misses).sum())
                    net = all_saved - int(backup.sum() + restore[-1])
                    cases[name] = dict(
                        slots=int(masks[i].sum()),
                        reserve_GiB=charge / GIB,
                        spill_D2H_GB=float(backup.sum() / 1e9),
                        restore_H2D_GB=float(restore[-1] / 1e9),
                        donor_reload_GB=float(donor_misses.sum() / 1e9),
                        net_saved_GB=net / 1e9,
                        net_fraction=net / int(base.sum()),
                        mean_late_saved_GB_per_grant=late / 30e9,
                        late_H2D_fraction=late / int(base[33:].sum()),
                        first_durable_payback_grant=0,
                    )
                    balance = np.cumsum(base - misses - backup) - restore
                    nonpositive = np.flatnonzero(balance <= 0)
                    first = int(nonpositive[-1]) + 2 if len(nonpositive) else 1
                    if first <= len(balance):
                        cases[name]["first_durable_payback_grant"] = first
                key = f"prefix_{start}_{gib}GiB"
                details[key] = dict(
                    selection_sha256=sha256(masks.tobytes()).hexdigest(), cases=cases
                )
                summary[key] = {
                    k: float(np.median([r[k] for r in cases.values()]))
                    for k in cases["synchronous"]
                }
                summary[key]["net_positive_cases"] = sum(
                    r["net_saved_GB"] > 0 for r in cases.values()
                )
    result = dict(
        checkpoint=ref["checkpoint"],
        fixture_sha256=digest(fixture),
        policy_sha256=original["policy_sha256"],
        header_index_sha256=ledger["publisher_index_sha256"],
        ledger_sha256=digest(ledger_file),
        planner_commit=commit,
        method_sha256={p: digest(HERE / p) for p in ("replay.rs", "price.py")},
        eligible_fixed_ids=int(eligible.sum()),
        existing_slots=int(caps.sum()),
        fixed_ids=int((host == 0).sum()),
        summary=summary,
        details=details,
        scope="Native slot and visit policy on 33 correlated offsets of four archived Q8 decode histories. A donor must match every cold expert's nine plane shapes, dtypes and byte sizes in its layer. Selection uses the prefix only. An occupied added slot starts with its original resident weight. Charge D2H once on first overwrite, ordinary H2D for every subsequent miss, and one full H2D restore for every non-original final owner. Restore cost is included in net and break-even figures. Traffic is measured in replay. Actual storage layout, DMA time, host memory headroom, cache reset and model outputs require a serving implementation.",
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
