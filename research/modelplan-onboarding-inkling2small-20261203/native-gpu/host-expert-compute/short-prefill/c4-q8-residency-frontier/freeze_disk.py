"""Build the file-backed 680-slot serving manifests from the recorded frontier."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

from frontier import HERE, SHORT, STOCK, inputs, policy, read, sha

sys.path.insert(0, str(SHORT / "c1-q8-adaptive-residency"))
from disk_layout import charge, difference, merge, signed_ranges, write


def freeze(out):
    out.mkdir(exist_ok=True)
    report_file = HERE / "prefill-first.json"
    study = read(report_file)
    arm = study["arms"]["680"]
    donors = [tuple(v) for v in study["cold_donor_ranking"][: arm["donors"]]]
    assert (
        sha256(np.asarray(donors, "<u2").tobytes()).hexdigest()
        == arm["ordered_donor_sha256"]
    )
    current = inputs()
    assert current["sources"] == study["source_sha256"]
    extent = SHORT / "kv-c4-k8v5/extent-backing"
    old = read(extent / "whole.json")
    stock_file = SHORT / "c4-cold-expert-backing/staged-placement.json"
    stock = read(stock_file)
    stages = read(extent / "stages.json")
    ledger_file = SHORT / "c4-shard-backing/control/range-ledger.json"
    ledger = read(ledger_file)
    assert (
        ledger["revision"]
        == stock["revision"]
        == study["checkpoint"]
        == old["checkpoint"]
        and sha(stock_file) == stages["placement_sha256"]
        and sha(extent / "whole.json") == stages["policy_sha256"]
        and sha(extent / "expert-ranges.npz") == old["geometry_sha256"]
    )
    existing = set(map(tuple, old["disk_backed_experts"]))
    rules, costs, backing = policy(read(STOCK), donors, current["host"], existing)
    assert len(existing) == 443 and existing.isdisjoint(donors)
    assert sum(map(len, rules["device_resident_ids"])) == arm["fixed"]
    assert sum(rules["borrowed_decode_cache_slots"][-1]) == arm["slots"]
    write(out / "expert-policy.json", rules)

    by_shard = defaultdict(list)
    with np.load(extent / "expert-ranges.npz", allow_pickle=False) as geometry:
        files = geometry["files"].tolist()
        runs = geometry["runs"]
        for donor in donors:
            for file_idx, lo, hi in runs[donor]:
                by_shard[files[file_idx]].append((int(lo), int(hi)))
    coverage = {}
    changes = {}
    for shard in stock["shards"]:
        name = shard["file"]
        wanted = merge(by_shard[name])
        assert not difference(wanted, shard["device_ranges"])
        assert merge(difference(shard["host_ranges"], wanted)) == merge(
            shard["host_ranges"]
        )
        for side in ("host", "device"):
            assert (
                charge(shard["header_and_marker_ranges"] + shard[side + "_ranges"])
                == shard[side + "_tmpfs_page_bytes"]
            )
        if wanted:
            coverage[name] = signed_ranges(ledger["objects"][name], wanted)
            changes[name] = dict(
                donor_payload_bytes=sum(hi - lo for lo, hi in wanted),
                donor_runs=len(wanted),
            )
    total = sum(v["donor_payload_bytes"] for v in changes.values())
    assert (
        total
        == int(costs[backing == 2].sum())
        == round(arm["file_payload_added_GB"] * 1e9)
    )
    selection = dict(
        old,
        disk_backed_experts=sorted(existing.union(donors)),
        overlay_expert_payload_bytes=old["overlay_expert_payload_bytes"] + total,
        scope="443 existing file-backed experts and 680 prefill-ranked fixed experts made available to the reusable cache. Every publisher expert byte is preserved.",
    )
    write(out / "disk-selection.json", selection)
    placement = dict(
        stock,
        host_payload=stock["host_payload"] + total,
        resident_payload=stock["resident_payload"] - total,
        base_decode_slot_bytes=stock["base_decode_slot_bytes"] + total,
        device_resident_ids=rules["device_resident_ids"],
        base_decode_slot_counts=rules["decode_cache_slots"],
    )
    assert (
        placement["resident_payload"]
        + placement["base_decode_slot_bytes"]
        + placement["shared_top8_upload_bytes"]
        == arm["native_gpu_charge_bytes"]
    )
    write(out / "disk-placement.json", placement)
    write(
        out / "disk-stages.json",
        dict(
            stages,
            parent_sha256=sha(stock_file),
            policy_sha256=sha(out / "disk-selection.json"),
            placement_sha256=sha(out / "disk-placement.json"),
            changed_shards=changes,
            expert_payload=placement["resident_payload"],
            gpu_resident_experts=arm["fixed"],
        ),
    )
    write(
        out / "donor-inputs.json",
        dict(
            checkpoint=stock["revision"],
            ledger_sha256=sha(ledger_file),
            objects=coverage,
        ),
    )
    proof = dict(
        checkpoint=stock["revision"],
        study_sha256=sha(report_file),
        native_policy_sha256=sha(out / "expert-policy.json"),
        candidate_placement_sha256=sha(out / "disk-placement.json"),
        candidate_stages_sha256=sha(out / "disk-stages.json"),
        source_placement_sha256=sha(stock_file),
        source_overlay_sha256=sha(extent / "whole.json"),
        selection_sha256=sha(out / "disk-selection.json"),
        donor_inputs_sha256=sha(out / "donor-inputs.json"),
        extra_slots=len(donors),
        donor_bytes=total,
        signed_source_bytes=sum(
            r["hi"] - r["lo"] for rows in coverage.values() for r in rows
        ),
        changed_weight_shards=len(changes),
        host_tmpfs_increment_bytes=0,
        device_wave_tmpfs_change_bytes=0,
        estimated_host_headroom_bytes=stock["estimated_host_headroom_bytes"],
        matched_base_gpu_charge_bytes=arm["native_gpu_charge_bytes"],
        previously_verified_experts=len(existing),
        file_overlay_experts=len(selection["disk_backed_experts"]),
        expected_overlay_payload_bytes=selection["overlay_expert_payload_bytes"],
        expected_native_checker_sha256=read(extent / "full-verification.json")[
            "native_checker_sha256"
        ],
        scope="Stock sparse boot and host extents retained verbatim. Additional file payload and measured source pressure apply independently of sparse tmpfs geometry.",
    )
    write(out / "disk-check.json", proof)
    return proof


if __name__ == "__main__":
    print(freeze(Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "disk"))
