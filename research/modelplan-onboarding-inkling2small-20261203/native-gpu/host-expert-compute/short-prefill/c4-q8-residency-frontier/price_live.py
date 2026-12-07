"""Reprice the frozen 680-slot policy only at a tier that explains captured serving counters."""

import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

from frontier import (
    HERE,
    SHORT,
    STOCK,
    compile_binaries,
    inputs,
    policy,
    read,
    replay,
    sha,
)


def matching(counters, rows, width, sizes):
    totals = rows.sum(axis=1)
    if width == 1:
        assert np.all(rows[:, :, 0] % sizes == 0)
        second = (rows[:, :, 0] // sizes).sum(axis=1)
        key = "expert_cache_misses"
    else:
        second = totals[:, 1]
        key = "pinned_retained_bytes"
    return [
        int(a) == r["expert_upload_bytes"] and int(b) == r.get(key, 0)
        for r, a, b in zip(counters, totals[:, 0], second, strict=True)
    ]


def price_case(work, data, mode, routes, tiers, counters, visited, windows):
    width = 1 if mode == "solo" else 4
    routes = np.asarray(routes)
    assert routes.shape == (63, 48, width, 8)
    assert (routes >= 0).all() and (routes < 384).all()
    assert (np.diff(np.sort(routes, axis=-1), axis=-1) > 0).all()
    host = data["host"]
    stock = read(STOCK)
    proof = read(HERE / "disk/disk-check.json")
    study_file = HERE / "prefill-first.json"
    assert (
        sha(study_file) == proof["study_sha256"]
        and sha(HERE / "disk/expert-policy.json") == proof["native_policy_sha256"]
    )
    donors = [tuple(p) for p in read(study_file)["cold_donor_ranking"][:680]]
    files = read(SHORT / "kv-c4-k8v5/extent-backing/whole.json")["disk_backed_experts"]
    base, _, backing = policy(stock, [], host, files)
    candidate, costs, more = policy(stock, donors, host, files)
    assert candidate == read(HERE / "disk/expert-policy.json")

    def run(layout, weights, sources, tier):
        caps = [layout["decode_cache_slots"], *layout["borrowed_decode_cache_slots"]][
            tier
        ]
        return replay(work, width, routes[None], weights, caps, sources, visited[None])[
            0
        ]

    counts = {}
    matched = []
    for tier in tiers:
        control = run(base, host, backing, tier)
        same = matching(counters, control, width, host.max(axis=1))
        counts[tier] = dict(all_grants=sum(same), late_grants=sum(same[-30:]))
        if all(same):
            matched.append((tier, control))
    result = dict(
        tier_checks=counts,
        matched_tiers=[tier for tier, _ in matched],
        actual_mean_late_upload_bytes=float(
            np.mean([c["expert_upload_bytes"] for c in counters[-30:]])
        ),
    )
    if len(matched) != 1:
        result["status"] = (
            "no unique tier reproduces all 63 native upload and cache counters"
        )
        return result
    tier, control = matched[0]
    treatment = run(candidate, costs, more, tier)
    totals = treatment.sum(axis=1)
    saved = (control[:, :, 0] - treatment[:, :, 0]).sum(axis=1)
    extra_prompt = int((visited * (costs - host)).sum())
    result.update(
        status="matched",
        candidate_mean_late_upload_bytes=float(totals[-30:, 0].mean()),
        candidate_late_donor_source_bytes=float(totals[-30:, 3].mean()),
        actual_route_estimated_63_grant_savings_bytes=int(saved.sum()),
        previously_captured_prompt_extra_bytes=extra_prompt,
        net_bytes_after_archived_prompt_and_actual_decode=int(saved.sum())
        - extra_prompt,
        marked_steps=[],
    )
    speed = read(SHORT / "c1-q8-route-capture/target-budget.json")["registered_GB_s"]
    for index, (window, same_io) in windows.items():
        original = control[index, :, 0]
        row = dict(
            grant=index + 1,
            same_inputs_and_outputs=bool(same_io),
            matching_layer_bytes=sum(
                int(n) == layer["expert_bytes"]
                for n, layer in zip(original, window["layers"], strict=True)
            ),
        )
        if row["same_inputs_and_outputs"] and row["matching_layer_bytes"] == 48:
            compute = np.array(
                [layer["routed_kernels_ms"] for layer in window["layers"]]
            )
            outside = window["kernels_outside_routed_windows_ms"]

            def duration(weights, scale):
                return float(
                    outside / scale
                    + np.maximum(compute / scale, weights / (speed * 1e6)).sum()
                )

            assert (
                abs(
                    duration(original, 1)
                    - window["optimistic_step_ms"]["registered_host_copy_replay"]
                )
                < 1e-6
            )
            row["optimistic_ms"] = {
                str(s): dict(
                    control=duration(original, s),
                    candidate=duration(treatment[index, :, 0], s),
                )
                for s in (1, 1.25, 1.5, 2)
            }
        result["marked_steps"].append(row)
    return result


def source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(mode):
    data = inputs()
    joint_folder = SHORT / "c4-q8-joint-shortlist"
    limits = read(joint_folder / "joint-ceiling.json")
    raw = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        compile_binaries(work)
        if mode == "solo":
            study = source(
                "captured_solo_residency", SHORT / "c1-q8-expert-residency/study.py"
            )
            cases = study.captured_cases()
            assert set(cases) == set(data["test_names"])
            cpu_rate = limits["rates_GB_s"]["registered_host_copy_replay"]
            target = source(
                "captured_solo_target", SHORT / "c1-q8-route-capture/price_target.py"
            )
            windows = target.solo_windows(cpu_rate)
            traces = read(SHORT / "c1-q8-solo-projections/c1-trace.json")["activity"][
                "steps"
            ]
            for name, case in cases.items():
                events = case["events"]
                matches = {}
                for w in windows:
                    if w["case"] != name:
                        continue
                    trace = next(
                        t
                        for t in traces
                        if t["arm"] == "tuned" and t["marker"] == w["marker"]
                    )
                    index = w["position"] - 1
                    e = events[index]
                    matches[index] = (
                        w,
                        (
                            trace["input"] == [[1, e["input"]]]
                            and trace["output"] == [e["output"]]
                            and trace["starting_positions"] == [e["position"]]
                        ),
                    )
                row = price_case(
                    work,
                    data,
                    mode,
                    np.asarray(case["routes"])[:, :, None, :],
                    [case["tier"]],
                    [e["counts"] for e in events],
                    data["solo_prefill"][data["test_names"].index(name)],
                    matches,
                )
                raw[name] = dict(
                    row,
                    archive_sha256=case["route_sha256"],
                    matched_prior_grants=sum(
                        e["matches_archived_grant"] for e in events
                    ),
                )
        else:
            folder = SHORT / "c4-q8-host-packs"
            report = read(folder / "c4-host-packs.json")
            archive = folder / "expert-routes.json.gz"
            cert = report["route_capture"]
            assert (
                report["checkpoint"] == data["checkpoint"]
                and sha(archive) == cert["archive_sha256"]
            )
            assert (
                cert["package_sha256"]
                == report["package_sha256"]
                == read(folder / "job.json")["package_sha256"]
            )
            records = json.loads(gzip.decompress(archive.read_bytes()))
            assert len(records) == cert["grants"] == 63
            prior = {}
            routes = []
            for row in records:
                sessions = dict(
                    zip(
                        (sid for sid, _ in row["batch"]),
                        row["starting_positions"],
                        strict=True,
                    )
                )
                assert len(sessions) == 4 and (
                    not prior
                    or all(prior[sid] + 1 == pos for sid, pos in sessions.items())
                )
                prior = sessions
                layers = sorted(row["expert_routes"])
                assert [layer for layer, _ in layers] == list(range(48))
                routes.append([ids for _, ids in layers])
            traces = read(joint_folder / "c4-joint-shortlist.json")["activity"]["steps"]
            matches = {}
            for w in limits["windows"]["joint_shortlist_decay"]:
                t = next(
                    t
                    for t in traces
                    if t["marker"] == w["marker"]
                    and t["arm"] == "joint_shortlist_decay"
                )
                index = w["position"] - 1
                e = records[index]
                matches[index] = (
                    w,
                    (
                        t["input"] == e["batch"]
                        and t["output"] == e["tokens"]
                        and t["starting_positions"] == e["starting_positions"]
                    ),
                )
            row = price_case(
                work,
                data,
                mode,
                np.asarray(routes).reshape(63, 48, 4, 8),
                range(9),
                [e["counters"] for e in records],
                data["joint_prefill"][0],
                matches,
            )
            raw["joint"] = dict(
                row,
                archive_sha256=sha(archive),
                matching_timed_grants=cert["timed_matching_grants"],
            )
    return dict(
        checkpoint=data["checkpoint"],
        policy_sha256=sha(HERE / "disk/expert-policy.json"),
        cases=raw,
        scope="Candidate byte counts replay native routes. Prompt bytes use previously recorded prefills. Layer service scenarios preserve observed GPU kernel times, require matching I/O and all 48 measured traffic values, and assume ideal registered PCIe overlap. Serving speed and quality require paired native trials.",
    )


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("solo", "joint"):
        raise SystemExit("usage: price_live.py {solo,joint} OUTPUT")
    Path(sys.argv[2]).write_text(json.dumps(main(sys.argv[1]), indent=2) + "\n")
