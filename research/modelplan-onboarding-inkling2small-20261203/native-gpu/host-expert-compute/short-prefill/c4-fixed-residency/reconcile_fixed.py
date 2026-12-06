"""Qualify both 2+26 expert maps and submit the four-client placement crossover."""

import fcntl
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
BASE = SHORT / "kv-c4-k8v5"
FIXED = BASE / "fixed-residency"
SWAPS = FIXED / "loader"
INCUMBENT = SHORT / "c4-shard-backing/candidate"
POLICY = (
    SHORT
    / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json"
)
DECAY = SHORT / "c4-decayed-retention"
BASE_PACKAGE = "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(path, value):
    data = (json.dumps(value, indent=2) + "\n").encode()
    if not path.is_file() or path.read_bytes() != data:
        temporary = path.with_suffix(".pending")
        temporary.write_bytes(data)
        temporary.replace(path)


def qualify(packs):
    fit = read(FIXED / "frozen-policy.json")
    source = read(INCUMBENT / "qualification.json")
    swapped = read(SWAPS / "qualification.json")
    assert swapped["fit_sha256"] == sha(FIXED / "frozen-policy.json") and fit[
        "policy_sha256"
    ] == sha(POLICY)
    assert (
        packs["checkpoint"]
        == fit["checkpoint"]
        == source["checkpoint"]
        == swapped["checkpoint"]
    )
    assert (
        sha(SWAPS / "qualification.json")
        == read(SWAPS / "pack-qualification.json")["qualification_sha256"]
    )
    # layout() authenticates the unmodified stock plan before installing either overlay.
    candidate = dict(
        swapped,
        original_stock_placement_sha256=source["original_stock_placement_sha256"],
    )
    store(HERE / "swaps-serving-qualification.json", candidate)
    assets = {}
    arms = {}
    maps = {}
    for arm, prefix, folder, policy, qualification, staged in (
        (
            "incumbent",
            "control",
            INCUMBENT,
            POLICY,
            INCUMBENT / "qualification.json",
            "control",
        ),
        (
            "swaps",
            "host-budget-long",
            SWAPS,
            SWAPS / "policy.json",
            HERE / "swaps-serving-qualification.json",
            "swaps",
        ),
    ):
        q = read(qualification)
        paths = dict(
            policy=policy,
            qualification=qualification,
            placement=folder / "placement.json",
            **{"range-ledger": folder / "range-ledger.json"},
        )
        assert (
            sha(policy) == q["policy_sha256"]
            and sha(paths["placement"]) == q["placement_sha256"]
        )
        assert sha(paths["range-ledger"]) == q["range_ledger_sha256"]
        manifest = folder / "host-pack-plan.json"
        assert sha(manifest) == packs["manifests"][staged]
        binding = read(manifest)
        assert (
            binding["placement_sha256"] == q["placement_sha256"]
            and binding["ledger_sha256"] == q["range_ledger_sha256"]
        )
        physical = read(paths["placement"])
        rules = read(policy)
        assert rules["device_resident_ids"] == physical["device_resident_ids"]
        assert (
            set(packs["arms"][staged])
            == set(physical["required_file_backing"])
            == {"model-00002.safetensors", "model-00026.safetensors"}
        )
        for entry in binding["objects"]:
            verified = packs["arms"][staged][entry["file"]]
            (variant,) = entry["variants"]
            assert (
                verified["retained_bytes"] == variant["host_bytes"]
                and verified["retained_sha256"] == variant["host_sha256"]
            )
        assets.update({f"{prefix}-{key}.json": path for key, path in paths.items()})
        assets[
            "control-host-pack-plan.json"
            if arm == "incumbent"
            else "host-pack-plan.json"
        ] = manifest
        maps[arm] = rules
        arms[arm] = {
            "policy_sha256": q["policy_sha256"],
            "placement_sha256": q["placement_sha256"],
            "range_ledger_sha256": q["range_ledger_sha256"],
            "host_streams": packs["arms"][staged],
            "resident_payload": physical["resident_payload"],
        }
    assert (
        arms["incumbent"]["resident_payload"]
        == arms["swaps"]["resident_payload"]
        == swapped["resident_payload_bytes"]
    )
    old, new = maps["incumbent"], maps["swaps"]
    assert old.keys() == new.keys() and all(
        old[k] == new[k] for k in old if k != "device_resident_ids"
    )
    changed = [set(group) for group in old["device_resident_ids"]]
    for layer, incoming, outgoing in fit["moves"]:
        changed[layer].remove(outgoing)
        assert incoming not in changed[layer]
        changed[layer].add(incoming)
    assert [sorted(ids) for ids in changed] == new["device_resident_ids"]
    study = {
        "checkpoint": fit["checkpoint"],
        "moves": len(fit["moves"]),
        "fixed_experts": fit["fixed_experts"],
        "mutable_slots": fit["mutable_slots"],
        "arms": arms,
        "fit_sha256": swapped["fit_sha256"],
        "cache": "k8v5",
        "concurrent_clients": 4,
        "context_limits": read(BASE / "armed.json")["session_contexts"],
    }
    store(HERE / "resident-study.json", study)
    assets["resident-study.json"] = HERE / "resident-study.json"
    return assets


def main():
    receipt = FIXED / "sponsor-pack-check.json"
    if not receipt.exists():
        return
    assets = qualify(read(receipt))
    parent = BASE / "kv-serving.json"
    if (
        "--qualify-only" in sys.argv
        or not parent.exists()
        or read(parent)["phase"] != "complete"
    ):
        return
    baseline = read(parent)
    assert (
        baseline["package_sha256"] == BASE_PACKAGE
        and baseline["concurrency"] == 4
        and len(baseline["arms"]["k8v5"]["rounds"]) == 2
    )
    binary = DECAY / "visit-retention.native"
    build = read(DECAY / "cache-build.json")
    assert (
        sha(binary) == build["binary_sha256"]
        and build["native_commit"] == "981bdb4d981a5d104436a23e9e54768017b47522"
    )
    assets.update(
        {
            "run.py": DECAY / "run.py",
            "focused_serving.py": HERE / "focused_serving.py",
            "retention_trial.py": DECAY / "focused_serving.py",
            "visit_serving.py": SHORT / "c4-deferred-retained/visit_serving.py",
            "heldout_http.py": DECAY / "heldout_http.py",
            "parent-result.json": parent,
            "cache-build.json": DECAY / "cache-build.json",
            "visit-retention.native": binary,
        }
    )
    spec = importlib.util.spec_from_file_location("kv_collector", BASE / "reconcile.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    collector.reconcile_lane(HERE, assets, "c4-fixed", "c4-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        main()
