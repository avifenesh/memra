"""Build and authenticate the native 77-donor loader inputs on the 2+26 backing pair."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from study import read, sha, save

REV = "a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e"
ROOT = "research/modelplan-onboarding-inkling2small-20261203/native-gpu/combined-memory-quality/"


def compact(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    temp.replace(path)


def build(repo, source, scanner_dir, original_policy, backing, fit, charges, output):
    policy = read(original_policy)
    physical = read(backing / "placement.json")
    qualification = read(backing / "qualification.json")
    chosen, pages = read(fit), read(charges)
    assert (
        qualification["policy_sha256"]
        == chosen["policy_sha256"]
        == sha(original_policy)
    )
    assert (
        qualification["placement_sha256"]
        == sha(backing / "placement.json")
        == pages["layouts"]["candidate"]["placement_sha256"]
    )
    assert pages["policy_sha256"] == sha(fit)
    assert (
        physical["required_file_backing"]
        == pages["layouts"]["candidate"]["file_backed"]
    )
    ids = [set(group) for group in policy["device_resident_ids"]]
    assert [sorted(group) for group in ids] == physical["device_resident_ids"]
    for layer, incoming, outgoing in chosen["moves"]:
        assert outgoing in ids[layer] and incoming not in ids[layer]
        ids[layer].remove(outgoing)
        ids[layer].add(incoming)
    selected = [sorted(group) for group in ids]
    assert sum(map(len, selected)) == chosen["fixed_experts"]
    candidate = dict(physical, device_resident_ids=selected)

    def content(name):
        return subprocess.check_output(
            ["git", "-C", repo, "show", REV + ":" + ROOT + name]
        )

    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "mel_expert_shard_plan.py"
        script.write_bytes(content(script.name))
        spec = importlib.util.spec_from_file_location("mel_planner", script)
        planner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(planner)
        proof = json.loads(content("mel-317-layout.json"))
        catalog = json.loads(content("catalog.json"))["exl3_317"]
        assert (
            proof["revision"]
            == catalog["revision"]
            == physical["revision"]
            == chosen["checkpoint"]
        )
        assert all(
            physical[key] == value
            for key, value in planner.analyse(
                source, proof, catalog, None, physical
            ).items()
        )
        candidate.update(planner.analyse(source, proof, catalog, None, candidate))
    arm = pages["layouts"]["candidate"]
    for row in candidate["shards"]:
        for wave in ("device", "host"):
            assert (
                row[wave + "_tmpfs_page_bytes"]
                == arm["shards"][row["file"]][wave]["candidate_pages_bytes"]
            )
    # The qualified control includes a 4 KiB filesystem allowance for each file-backed shard.
    # Only the changed payload pages alter that existing headroom.
    host_delta, device_delta = [
        arm["pages"][wave][1] - arm["pages"][wave][0] for wave in ("host", "device")
    ]
    candidate["historical_host_headroom_bytes"] -= host_delta
    candidate["estimated_host_headroom_bytes"] -= host_delta
    candidate["device_wave_host_headroom_bytes"] -= device_delta
    output.mkdir(parents=True, exist_ok=True)
    compact(output / "policy.json", dict(policy, device_resident_ids=selected))
    compact(output / "placement.json", candidate)
    scanner = scanner_dir / "range_ledger.py"
    assert (
        sha(scanner)
        == "eb2c5a3aa543d3e9dd4e8630429b47eba0f5087752524af11a799fd387d6978e"
    )
    assert (
        sha(scanner_dir / "plan.py")
        == "bcf78f3278a0cd2aaf1fc7f2fe3291d11c3ed7f4ee3d265d1e0717e67ffe7dbe"
    )
    subprocess.run(
        [sys.executable, scanner, source, output / "placement.json", output], check=True
    )
    ledger = read(output / "range-ledger.json")
    old = read(backing / "range-ledger.json")
    assert sha(backing / "range-ledger.json") == qualification["range_ledger_sha256"]
    assert (
        ledger["placement_sha256"] == sha(output / "placement.json")
        and ledger["revision"] == chosen["checkpoint"]
    )
    assert ledger["publisher_index_sha256"] == old["publisher_index_sha256"]
    assert set(ledger["objects"]) == set(old["objects"])
    changed = {wave: [] for wave in ("device", "host")}
    publisher_bytes = 0
    for name, new in ledger["objects"].items():
        baseline = old["objects"][name]
        publisher_bytes += new["bytes"]
        for key in ("bytes", "publisher_sha256", "metadata_sha256"):
            assert new[key] == baseline[key]
        for wave in changed:
            assert new[wave]["retained_bytes"] == baseline[wave]["retained_bytes"]
            if new[wave]["retained_sha256"] != baseline[wave]["retained_sha256"]:
                changed[wave].append(name)
    assert set(changed["device"]) == set(changed["host"]) and len(changed["device"]) > 0
    save(
        output / "qualification.json",
        dict(
            checkpoint=chosen["checkpoint"],
            fit_sha256=sha(fit),
            policy_sha256=sha(output / "policy.json"),
            placement_sha256=sha(output / "placement.json"),
            range_ledger_sha256=sha(output / "range-ledger.json"),
            full_publisher_bytes_verified=publisher_bytes,
            publisher_shards_verified=len(ledger["objects"]),
            changed_weight_shards=sorted(changed["device"]),
            file_backed=candidate["required_file_backing"],
            mutable_slots=chosen["mutable_slots"],
            fixed_experts=chosen["fixed_experts"],
            resident_payload_bytes=candidate["resident_payload"],
            page_verified_against_independent_offsets=True,
            headroom_bytes={
                "device_preload": candidate["device_wave_host_headroom_bytes"],
                "host_preload": candidate["historical_host_headroom_bytes"],
            },
            scope="CPU publisher pass and native placement planner input. Serving admission, per-file host-pack variants, K8/V5 logits and timings are separate.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "repo",
        "source",
        "scanner_dir",
        "original_policy",
        "backing",
        "fit",
        "charges",
        "output",
    ):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
