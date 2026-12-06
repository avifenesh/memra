"""Bind two file-backing choices to the identical 77-donor expert layout and prove both preload waves."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    pending.replace(path)


def qualify(short, bench, output):
    sys.path.insert(0, str(short / "sharding/wave-cache"))
    from check_file_home import exercise
    from host_pack import capture, pack_path
    from variant_pack import slices_for

    visits = short / "retained-transfer/divergence/native-visits"
    old = visits / "host-budget-layout-90"
    base = load(old / "placement.json")
    base_sha = digest(old / "placement.json")
    qualification = load(old / "qualification.json")
    ledger = load(old / "range-ledger.json")
    assert base_sha == qualification["placement_sha256"] == ledger["placement_sha256"]
    assert (
        qualification["donor_slots"] == 77
        and qualification["largest_cache_tier"] == 426
    )
    assert qualification["policy_sha256"] == digest(old / "policy.json")
    assert qualification["range_ledger_sha256"] == digest(old / "range-ledger.json")
    stock = load(short / "sharding/wave-cache/variant-plan.json")["objects"]
    fixed = load(visits / "native-homes/shard-pair/variant-plan.json")["objects"]
    stock = {entry["file"]: entry for entry in stock}
    published = {entry["file"]: entry for entry in fixed}
    exposure = load(bench / "kv-precision/c4-shard-exposure.json")
    assert (
        exposure["checkpoint"] == base["revision"]
        and exposure["policy_sha256"] == qualification["policy_sha256"]
    )
    assert exposure["lower"] == exposure["route_windows"] == 33
    source = bench / "combined-memory-backup/mel-full-source"
    cache = bench / "verified-host-packs"
    rows = {r["file"]: r for r in base["shards"]}
    page = os.sysconf("SC_PAGE_SIZE")
    assert page == 4096
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        checkpoint=base["revision"],
        original_placement_sha256=base_sha,
        policy_sha256=qualification["policy_sha256"],
        donor_slots=77,
        mutable_layer_slots=426,
        arms={},
    )
    for arm, pair in [
        ("control", exposure["control_pair"]),
        ("candidate", exposure["candidate_pair"]),
    ]:
        assert len(pair) == len(set(pair)) == 2
        relief = {
            side: sum(rows[name][side + "_tmpfs_page_bytes"] - page for name in pair)
            for side in ("host", "device")
        }
        compulsory = {
            side: base["retained_tmpfs_pages"][side] - relief[side] for side in relief
        }
        physical = dict(
            base,
            required_file_backing=pair,
            historical_host_headroom_bytes=base["historical_host_budget_bytes"]
            - compulsory["host"],
            estimated_host_headroom_bytes=base["host_available_budget_bytes"]
            - compulsory["host"],
            device_wave_host_headroom_bytes=base["host_available_budget_bytes"]
            - compulsory["device"],
        )
        assert (
            physical["historical_host_headroom_bytes"] > 0
            and physical["device_wave_host_headroom_bytes"] > 0
        )
        target = output / arm
        target.mkdir(exist_ok=True)
        write(target / "placement.json", physical)
        placement_sha = digest(target / "placement.json")
        write(
            target / "range-ledger.json", dict(ledger, placement_sha256=placement_sha)
        )
        ledger_sha = digest(target / "range-ledger.json")
        write(
            target / "qualification.json",
            dict(
                qualification,
                placement_sha256=placement_sha,
                range_ledger_sha256=ledger_sha,
                required_file_backing=pair,
                guaranteed_file_backed_page_bytes=relief,
                available_at_historic_floor_bytes=physical[
                    "historical_host_headroom_bytes"
                ],
                maximum_compulsory_host_bytes=compulsory["host"],
            ),
        )
        packs = []
        for name in pair:
            row = rows[name]
            proof = ledger["objects"][name]
            host = proof["host"]
            entry = dict(stock[name] if name in stock else published[name])
            assert (
                entry["source_sha256"],
                entry["source_bytes"],
                entry["metadata_sha256"],
            ) == (proof["publisher_sha256"], proof["bytes"], proof["metadata_sha256"])
            assert entry["metadata_ranges"] == row["header_and_marker_ranges"]
            variant = dict(
                ranges=row["host_ranges"],
                host_sha256=host["retained_sha256"],
                host_bytes=host["retained_bytes"],
                placements=[placement_sha],
            )
            if name in stock:
                retained = next(
                    v for v in entry["variants"] if base_sha in v["placements"]
                )
                assert all(
                    retained[k] == variant[k]
                    for k in ("ranges", "host_sha256", "host_bytes")
                )
            else:
                # Every selected byte already occurs in the 333-donor pack for shard 26.
                # The existing variant reader requires a second extent, empty for a subset.
                empty = dict(
                    ranges=[], host_sha256=hashlib.sha256(b"").hexdigest(), host_bytes=0
                )
                assert capture(source / name, cache, dict(entry, **empty)) == pack_path(
                    cache, empty
                )
                entry["extra"] = empty
            entry["variants"] = [variant]
            assert (
                sum(span[3] for span in slices_for(entry, variant))
                == variant["host_bytes"]
            )
            packs.append(entry)
        manifest = dict(
            checkpoint=base["revision"],
            placement_sha256=placement_sha,
            ledger_sha256=ledger_sha,
            objects=packs,
        )
        write(target / "host-pack-plan.json", manifest)
        result = exercise(manifest, physical, source, cache, cache / "reference")
        assert (
            result["full_payload_readback"]
            and result["production_metadata_handoff"]
            and set(result["native_indexed_reader"]) == {"host", "device"}
        )
        for name in pair:
            stored = ledger["objects"][name]
            assert (
                result["host_proofs"][name]["retained_sha256"],
                result["host_proofs"][name]["retained_bytes"],
            ) == (stored["host"]["retained_sha256"], stored["host"]["retained_bytes"])
            assert result["host_proofs"][name]["wire_bytes"] == 0
            assert tuple(result["device_proofs"][name]) == (
                stored["device"]["retained_sha256"],
                stored["device"]["retained_bytes"],
            )
        assert all(
            result["full_model_expected_tmpfs_bytes"][side] <= compulsory[side]
            for side in compulsory
        )
        write(target / "file-home-check.json", result)
        report["arms"][arm] = dict(
            files=pair,
            placement_sha256=placement_sha,
            range_ledger_sha256=ledger_sha,
            host_pack_plan_sha256=digest(target / "host-pack-plan.json"),
            physical_proof_sha256=digest(target / "file-home-check.json"),
            historical_host_headroom_bytes=physical["historical_host_headroom_bytes"],
            full_model_expected_tmpfs_bytes=result["full_model_expected_tmpfs_bytes"],
        )
        print(arm, pair, result["full_model_expected_tmpfs_bytes"], flush=True)
    control = load(output / "control/placement.json")
    candidate = load(output / "candidate/placement.json")
    assert {k for k in control if control[k] != candidate[k]} == {
        "required_file_backing",
        "historical_host_headroom_bytes",
        "estimated_host_headroom_bytes",
        "device_wave_host_headroom_bytes",
    }
    assert all(
        load(output / arm / "range-ledger.json")["objects"] == ledger["objects"]
        for arm in ("control", "candidate")
    )
    write(output / "verified.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("short", "bench", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    qualify(args.short, args.bench, args.output)
