"""Freeze donor choices before held-out replay and price a native loader policy with cold decode slots."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from price import GIB, digest, geometry, read

HERE = Path(__file__).resolve().parent


def merge(spans):
    result = []
    for lo, hi in sorted(spans, key=lambda span: (span[0], span[1])):
        assert lo < hi
        if result and result[-1][1] >= lo:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])
    return result


def pages(spans):
    return sum(
        end - start
        for start, end in merge(
            [(lo // 4096 * 4096, (hi + 4095) // 4096 * 4096) for lo, hi in spans]
        )
    )


def ranges(headers, ledger):
    experts = defaultdict(list)
    pattern = re.compile(
        r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(\d+)\.w[123]\.(trellis|suh|svh)"
    )
    for filename, record in ledger["objects"].items():
        path = headers / (filename + ".metadata")
        assert digest(path) == record["metadata_sha256"]
        raw = path.read_bytes()
        offset = 8 + int.from_bytes(raw[:8], "little")
        for key, value in json.loads(raw[8:offset]).items():
            m = pattern.fullmatch(key)
            if m:
                lo, hi = value["data_offsets"]
                experts[int(m[1]), int(m[2])].append(
                    (filename, offset + lo, offset + hi)
                )
    return experts


def page_price(layout, selected, extents):
    additions = defaultdict(list)
    for pair in selected:
        for file, lo, hi in extents[pair]:
            additions[file].append((lo, hi))
    tmpfs = file_bytes = 0
    for row in layout["shards"]:
        file = row["file"]
        added = additions[file]
        union = merge(row["host_ranges"] + added)
        assert sum(hi - lo for lo, hi in union) == sum(
            hi - lo for lo, hi in row["host_ranges"] + added
        )
        assert sum(hi - lo for lo, hi in merge(row["device_ranges"] + added)) == sum(
            hi - lo for lo, hi in row["device_ranges"]
        )
        before = pages(row["host_ranges"] + row["header_and_marker_ranges"])
        assert before == row["host_tmpfs_page_bytes"]
        if file in layout["required_file_backing"]:
            file_bytes += sum(hi - lo for lo, hi in added)
        else:
            tmpfs += pages(union + row["header_and_marker_ranges"]) - before
    return dict(
        extra_tmpfs_pages_bytes=tmpfs,
        extra_file_payload_bytes=file_bytes,
        estimated_host_wave_headroom_bytes=layout["estimated_host_headroom_bytes"]
        - tmpfs,
    )


def native_geometry(work, price, full, policy):
    fixed = np.zeros_like(full)
    for layer, ids in enumerate(policy["device_resident_ids"]):
        fixed[layer, ids] = 1
    args = (
        [price, 2 << 20],
        full,
        fixed,
        policy["decode_cache_slots"],
        policy["borrowed_decode_cache_slots"],
    )
    np.concatenate([np.array(x, "<u8").ravel() for x in args]).tofile(
        work / "geometry.dat"
    )
    lines = subprocess.check_output(
        [work / "geometry", work / "geometry.dat"], text=True
    ).splitlines()
    assert len(lines) == 9
    return list(map(int, lines[0].split())), lines[1:]


def select(moves, full, budget):
    # Interleave the existing frozen donor order across layers without scoring on the evaluation prompts.
    by_layer = defaultdict(list)
    for layer, _, donor in moves:
        by_layer[layer].append(donor)
    result = []
    for _, layer, donor in sorted(
        (i, l, e) for l, row in by_layer.items() for i, e in enumerate(row)
    ):
        n = (int(full[layer, donor]) + 4095) // 4096 * 4096
        if n <= budget:
            budget -= n
            result.append((layer, donor))
    assert len(set(result)) == len(result)
    return result


def analyze(short, repo, headers, runtime, prompts, output):
    src = short / "kv-c4-k8v5/fixed-residency"
    sys.path.insert(0, str(src))
    from study import replay

    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    old = read(short / "kv-c4-k8v5/cache-retention/c4-native-retention-report.json")
    suite = read(short / "c4-q8-sharding/frontier.json")
    placement_file = short / "c4-shard-backing/control/placement.json"
    ledger = read(short / "c4-shard-backing/control/range-ledger.json")
    placement = read(placement_file)
    policy_file = (
        runtime
        / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json"
    )
    policy = read(policy_file)
    assert (
        digest(fixture) == old["fixture_sha256"]
        and digest(policy_file) == old["policy_sha256"]
    )
    assert policy["device_resident_ids"] == placement["device_resident_ids"]
    held_tokens = {
        m["token_sha256"] for m in read(runtime / "descriptors/input.json")["members"]
    }
    with np.load(fixture, allow_pickle=False) as f:
        names, host, caps = f["names"].tolist(), f["host_bytes"], f["slots"]
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4)
    assert np.array_equal(caps, policy["borrowed_decode_cache_slots"][-1])
    assert len(names) == 33
    full, eligible = geometry(headers, ledger, host)
    extents = ranges(headers, ledger)
    cases = read(short / "kv-c4-k8v5/kv-serving.json")["cases"]
    prompt_plan = json.loads(
        gzip.decompress((prompts / "schedules.json.gz").read_bytes())
    )
    route_path = prompts / "prompt-routes.txt"
    assert digest(route_path) == prompt_plan["source_sha256"][route_path.name]
    all_prompts = np.split(
        np.loadtxt(route_path, dtype="<u2").reshape(-1, 48, 8),
        np.cumsum(prompt_plan["lengths"])[:-1],
    )
    assert [prompt_plan["cases"][i] for i in prompt_plan["c4_slots"]] == cases
    burst = np.concatenate([all_prompts[i] for i in prompt_plan["c4_slots"]])
    assert len(burst) == 795
    visited = np.zeros_like(host, bool)
    for l in range(48):
        visited[l, burst[:, l].ravel()] = True
    control_prompt = int(host[visited].sum(dtype=np.uint64))
    assert control_prompt == prompt_plan["c4_joint_bytes"]
    output.mkdir(exist_ok=True, parents=True)
    commit = suite["commits"]["stock"]
    result = dict(
        checkpoint=ledger["revision"],
        policy_sha256=digest(policy_file),
        placement_sha256=digest(placement_file),
        fixture_sha256=digest(fixture),
        native_commit=commit,
        study_sha256=digest(HERE / "static.py"),
        validation_sha256=digest(HERE / "loader_geometry.rs"),
        cases=names,
        arms={},
    )
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)

        def source(name):
            return subprocess.check_output(
                [
                    "git",
                    "-C",
                    repo,
                    "show",
                    f"{commit}:crates/memra-engine/src/inkling2_gpu/{name}",
                ]
            )

        for name, sha in suite["schedules"]["stock"]["source_sha256"].items():
            (work / name).write_bytes(source(name))
            assert digest(work / name) == sha
        (work / "main.rs").write_bytes((src / "replay.rs").read_bytes())
        text = source("exl3.rs").decode()

        def span(start, end):
            return text[text.index(start) : text.index(end, text.index(start))]

        (work / "native_geometry.rs").write_text(
            span("pub(super) struct ExpertShards", "pub(super) enum Source").replace(
                "pub(super)", "pub"
            )
            + span("pub(super) struct DecodeTier", "#[test]").replace(
                "pub(super)", "pub"
            )
        )
        (work / "geometry.rs").write_bytes((HERE / "loader_geometry.rs").read_bytes())
        for name, binary in [("main", "replay"), ("geometry", "geometry")]:
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    "-A",
                    "dead_code",
                    "-O",
                    work / (name + ".rs"),
                    "-o",
                    work / binary,
                ],
                check=True,
            )
        control_geometry, control_tiers = native_geometry(
            work, placement["budget"], full, policy
        )
        _, base = replay(work, routes, host, caps)
        for i, n in enumerate(names):
            ref = suite["schedules"]["stock"]["cases"][n]["late_steps"]
            assert int(base[i, :, 0].sum()) == old["cases"][n]["native_full"]
            assert base[i, 33:, 0].tolist() == [r["gpu_weight_bytes"] for r in ref]
            assert base[i, 33:, 1].tolist() == [r["retained_fill_bytes"] for r in ref]
        for name, path, budget in [
            ("conservative", src / "frozen-policy.json", 2 * GIB)
        ] + [
            (f"mean_{b}GiB", src / "mean/frozen-policy.json", b * GIB)
            for b in (1, 2, 4)
        ]:
            frozen = read(path)
            assert (
                frozen["policy_sha256"] == digest(policy_file)
                and frozen["checkpoint"] == ledger["revision"]
            )
            assert len(frozen["training_token_sha256"]) == 8 and held_tokens.isdisjoint(
                frozen["training_token_sha256"].values()
            )
            assert set(cases).isdisjoint(frozen["training"])
            selected = select(frozen["moves"], full, budget)
            if name == "conservative":
                assert len(selected) == len(frozen["moves"]) == 98
            costs = host.copy()
            fixed = [set(row) for row in policy["device_resident_ids"]]
            delta = np.zeros(48, int)
            for l, e in selected:
                assert (
                    eligible[l, e]
                    and len(extents[l, e]) == 9
                    and int(full[l, e]) == sum(hi - lo for _, lo, hi in extents[l, e])
                )
                fixed[l].remove(e)
                delta[l] += 1
                costs[l, e] = full[l, e]
            candidate = dict(
                policy,
                device_resident_ids=[sorted(row) for row in fixed],
                decode_cache_slots=(
                    np.asarray(policy["decode_cache_slots"]) + delta
                ).tolist(),
                borrowed_decode_cache_slots=(
                    np.asarray(policy["borrowed_decode_cache_slots"]) + delta
                ).tolist(),
            )
            payload = int((costs.astype(np.int64) - host).sum())
            check, tiers = native_geometry(work, placement["budget"], full, candidate)
            assert tiers == control_tiers and check == [
                control_geometry[0] - payload,
                control_geometry[1] + payload,
                control_geometry[2],
            ]
            policy_out = output / (name + "-policy.json")
            policy_out.write_text(json.dumps(candidate, separators=(",", ":")) + "\n")
            _, trial = replay(work, routes, costs, caps + delta)
            late = (base[:, 33:, 0].astype(np.int64) - trial[:, 33:, 0]).sum(axis=1)
            decode = (base[:, :, 0].astype(np.int64) - trial[:, :, 0]).sum(axis=1)
            prompt_delta = int(costs[visited].sum(dtype=np.uint64)) - control_prompt
            net = decode - prompt_delta
            result["arms"][name] = dict(
                training_policy_sha256=digest(path),
                native_policy_sha256=digest(policy_out),
                fixed_ids=sum(map(len, fixed)),
                extra_slots=len(selected),
                base_slots=sum(candidate["decode_cache_slots"]),
                max_slots=sum(candidate["borrowed_decode_cache_slots"][-1]),
                donor_weight_bytes=payload,
                device_budget_delta=0,
                borrowed_tier_offsets_and_payload_equal=True,
                **page_price(placement, selected, extents),
                joint_prompt_extra_bytes=prompt_delta,
                joint_prompt_base_bytes=control_prompt,
                late_median_GB_saved_per_4_tokens=float(np.median(late) / 30e9),
                late_median_fraction_saved=float(
                    np.median(late / base[:, 33:, 0].sum(axis=1))
                ),
                full_decode_median_GB_saved=float(np.median(decode) / 1e9),
                decode_plus_joint_prompt_median_GB_saved=float(np.median(net) / 1e9),
                positive_net_cases=int((net > 0).sum()),
                net_worst_GB=float(net.min() / 1e9),
                late_saved_bytes=late.tolist(),
                decode_saved_bytes=decode.tolist(),
            )
    result["scope"] = (
        "Same frozen donors across 33 offsets of four held-out Q8 histories. Native cold slot reset, four-session visit retention, full 8-tier capacity. Joint prompt traffic counts unique routed weights in one 795-token grant. Exact nine-plane geometry, host sparse-page unions and native admission; actual backing availability, transient CUDA allocation, latency and numerical outputs require the sponsored serving test."
    )
    (output / "static.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
