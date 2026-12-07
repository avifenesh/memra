"""Bind cache-policy projections to authentic resident-first kernel and transfer windows."""

import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from study import HERE, SHORT, METHODS, POLICIES, digest, replay, read

sys.path.insert(0, str(HERE.parent))
from resident_windows import current


def price_windows(verified, windows, events, widths, link):
    projected = []
    for event in verified:
        if not (
            event["same_inputs_and_outputs"]
            and event["matching_layer_bytes"] == len(widths)
        ):
            continue
        step = event["grant"]
        assert 34 <= step <= 63
        window = windows[step]
        kernels = np.array([l["routed_kernels_ms"] for l in window["layers"]])
        outside = window["kernels_outside_routed_windows_ms"]
        observed = np.array([l["expert_bytes"] for l in window["layers"]])

        def time_ms(bytes_, speed):
            return float(
                outside / speed
                + np.maximum(kernels / speed, bytes_ / (link * 1e6)).sum()
            )

        assert abs(time_ms(observed, 1) - event["optimistic_ms"]["1"]["control"]) < 1e-6
        counts = events[:, step - 34] * widths
        projected.append(
            dict(
                grant=step,
                measured_kernel_ms=window["kernel_only_ms"],
                observed_ideal_overlap_ms=time_ms(observed, 1),
                methods={
                    name: dict(
                        host_bytes=int(host.sum()),
                        ideal_ms_at_measured_kernels=time_ms(host, 1),
                        ideal_ms_at_2x_kernels=time_ms(host, 2),
                    )
                    for name, host in zip(METHODS, counts, strict=True)
                },
            )
        )
    return projected


def self_check():
    windows, _ = current()
    window = windows[0]
    widths = np.array(
        read(SHORT / "c4-q8-host-packs/weight-layout.json")["expert_bytes_by_layer"]
    )
    observed = np.array([l["expert_bytes"] for l in window["layers"]])
    assert np.all(observed % widths == 0)
    counts = np.broadcast_to(observed // widths, (4, 30, 48)).copy()
    row = dict(
        grant=window["position"],
        matching_layer_bytes=48,
        same_inputs_and_outputs=True,
        optimistic_ms={
            "1": {
                "control": window["optimistic_step_ms"]["registered_host_copy_replay"]
            }
        },
    )
    lookup = {row["grant"]: window}
    rate = read(SHORT / "c4-q8-registered-resident/occupied-context.json")[
        "sustained_registered_link_GB_s"
    ]
    positives = price_windows([row], lookup, counts, widths, rate)
    assert len(positives) == 1 and all(
        abs(v["ideal_ms_at_measured_kernels"] - row["optimistic_ms"]["1"]["control"])
        < 1e-6
        for v in positives[0]["methods"].values()
    )
    assert not price_windows(
        [dict(row, matching_layer_bytes=47), dict(row, same_inputs_and_outputs=False)],
        lookup,
        counts,
        widths,
        rate,
    )
    return dict(
        reconstructed_measured_layer_budget=True,
        rejected_partial_layer_match=True,
        rejected_token_mismatch=True,
    )


def run():
    joined = HERE.parent / "actual-joint.json"
    if not joined.exists():
        return
    group_study = read(HERE / "slot-study.json")
    source = SHORT / "c4-q8-host-packs"
    raw = source / "expert-routes.json.gz"
    result = read(joined)
    qualified = result["cases"]["joint"]
    hashes = {
        p.name: digest(p)
        for p in (
            joined,
            raw,
            Path(__file__),
            HERE / "slot-study.json",
            HERE / "replay.cpp",
        )
    }
    output = HERE / "live-windows.json"
    if output.exists() and read(output)["source_sha256"] == hashes:
        return
    cert = read(source / "c4-host-packs.json")["route_capture"]
    assert result["checkpoint"] == group_study["checkpoint"]
    assert qualified["archive_sha256"] == digest(raw) == cert["archive_sha256"]
    assert cert["package_sha256"] == read(source / "job.json")["package_sha256"]
    outcome = dict(source_sha256=hashes, status=qualified["status"], marked=[])
    if qualified["status"] == "matched":
        (tier,) = qualified["matched_tiers"]
        routes = np.array(
            [
                [ids for _, ids in sorted(r["expert_routes"])]
                for r in json.loads(gzip.decompress(raw.read_bytes()))
            ]
        )
        assert routes.reshape(63, 48, 4, 8).shape == (63, 48, 4, 8)
        windows, _ = current()
        lookup = {w["position"]: w for w in windows}
        widths = np.array(read(source / "weight-layout.json")["expert_bytes_by_layer"])
        rate = read(SHORT / "c4-q8-registered-resident/occupied-context.json")[
            "sustained_registered_link_GB_s"
        ]
        outcome["tier"] = tier
        outcome["marked"] = {}
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            work = Path(tmp)
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-std=c++17",
                    HERE / "replay.cpp",
                    "-o",
                    work / "replay",
                ],
                check=True,
            )
            for name, path in POLICIES.items():
                assert (
                    digest(path)
                    == group_study["source_sha256"][str(path.relative_to(SHORT.parent))]
                )
                policy = read(path)
                fixed = np.zeros((48, 384), dtype=bool)
                for layer, ids in enumerate(policy["device_resident_ids"]):
                    fixed[layer, ids] = True
                slots = [
                    policy["decode_cache_slots"],
                    *policy["borrowed_decode_cache_slots"],
                ][tier]
                counts = replay(
                    work,
                    routes.reshape(1, 63, 48, 32),
                    fixed,
                    slots,
                    group_study["class_by_layer"],
                    33,
                )[0]
                outcome["marked"][name] = price_windows(
                    qualified["marked_steps"], lookup, counts, widths, rate
                )
    outcome["scope"] = (
        "Counterfactual transfer traffic with real resident-first kernel times only where all 48 layer byte counts and native input/output sequences match the sampled serving grant."
    )
    pending = output.with_suffix(".pending")
    pending.write_text(json.dumps(outcome, indent=2) + "\n")
    pending.replace(output)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        print(json.dumps(self_check()))
    else:
        run()
