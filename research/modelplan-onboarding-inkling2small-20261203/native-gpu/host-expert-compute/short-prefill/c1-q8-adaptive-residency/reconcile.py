"""Select the strongest measured control, authenticate deployment, and collect bracketed live results."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from placement_receipt import verify

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module

ENGINE = "/data/workspace/inkling-small/engine"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def backing_weights(layout=HERE):
    stock = set(
        map(
            tuple,
            read(SHORT / "kv-c4-k8v5/extent-backing/whole.json")["disk_backed_experts"],
        )
    )
    all_backed = set(
        map(tuple, read(layout / "disk/disk-selection.json")["disk_backed_experts"])
    )
    donors = sorted(all_backed - stock)
    sizes = read(SHORT / "c4-q8-host-packs/weight-layout.json")["expert_bytes_by_layer"]
    proof = read(layout / "disk/disk-check.json")
    assert stock.issubset(all_backed) and len(donors) == proof["extra_slots"] > 0
    assert sum(sizes[layer] for layer, _ in donors) == proof["donor_bytes"]
    return dict(
        original_file_experts=sorted(stock),
        donated_file_experts=donors,
        expert_bytes_by_layer=sizes,
    )


def select(folder, layout=HERE):
    base = SHORT / "c1-q8-solo-projections"
    p = base / "c1-trace.json"
    proof = read(base / "original-client-check.json")
    assert (
        sha(p) == proof["report_sha256"] and proof["verified_original_turn_files"] == 16
    )
    best = (proof["pooled_candidate_tok_s"], False, False, p, proof["report_sha256"])
    combo = SHORT / "c1-q8-segmented-projections"
    c = combo / "cumulative.json"
    if c.exists():
        result = read(c)
        if (
            result["phase"] == "complete"
            and min(result["paired_speedups"]) > 1
            and result["pooled_candidate_tok_s"] > best[0]
        ):
            assert result["verified_upload_grants"] == 1008
            dest = combo / "c1-trace.json"
            if not (combo / "original-client-check.json").exists():
                subprocess.run(
                    [sys.executable, str(combo / "collect_verified.py")],
                    check=True,
                    timeout=140,
                )
            assert (
                read(combo / "original-client-check.json")[
                    "verified_original_turn_files"
                ]
                == 16
            )
            assert (
                sha(dest) == result["report_sha256"]
                and read(dest)["quality"]["measured_quality_preserved"]
            )
            best = (
                result["pooled_candidate_tok_s"],
                True,
                False,
                dest,
                result["report_sha256"],
            )
    decay = SHORT / "c1-q8-visit-decay"
    c = decay / "original-client-check.json"
    if c.exists():
        result = read(c)
        rates = [r["tok_s"] for r in result["rounds"] if r["arm"] == "tuned"]
        rate = 2 / sum(1 / x for x in rates)
        if rate > best[0] and result["eligible_for_speed_promotion"]:
            dest = decay / "c1-trace.json"
            assert (
                result["verified_original_turn_files"] == 16
                and sha(dest) == result["report_sha256"]
                and read(dest)["quality"]["measured_quality_preserved"]
            )
            best = (
                rate,
                result["control"]["segmented"],
                True,
                dest,
                result["report_sha256"],
            )
    rate, segmented, decayed, src, digest = best
    budget = read(SHORT / "kv-c4-k8v5/slot-placement/restored/budget.json")
    tier = budget["stock_tier_physical_bytes"]
    assert len(set(tier)) == len(tier) == 9
    dest = folder / "serving-control.json"
    shutil.copyfile(src, dest)
    assert sha(dest) == digest
    save(
        folder / "control-setting.json",
        dict(
            pooled_qualified_tok_s=rate,
            segmented=segmented,
            decay=decayed,
            control_report_sha256=digest,
            borrowed_tier_bytes=tier,
            **backing_weights(layout),
        ),
    )


def check_guest(folder, package):
    cmd = [
        "instabox",
        "exec",
        "--timeout",
        "75",
        "rtx6000",
        "--",
        "/opt/venv/bin/python",
        "-c",
        (HERE / "check_composed.py").read_text(),
        folder,
        package,
        ENGINE,
    ]
    result = json.loads(subprocess.check_output(cmd, text=True, timeout=95))
    assert result["request_checks"] == 16 and result["package_sha256"] == package
    return result


ASSETS = (
    "run.py",
    "focused_serving.py",
    "placement_receipt.py",
    "control-setting.json",
    "serving-control.json",
)
DISK_ASSETS = (
    "disk-check.json",
    "disk-selection.json",
    "disk-placement.json",
    "disk-stages.json",
    "disk-qualified.json",
)
REMOTE = "/home/avifenesh/bench-runs/memra-inkling2-small/kv-precision/c1-q8-adaptive-residency/disk/disk-qualified.json"


def collect_disk():
    local = HERE / "disk/disk-qualified.json"
    if not local.exists():
        exists = subprocess.run(["ssh", "linux", "test", "-f", REMOTE], timeout=20)
        if exists.returncode == 1:
            return False
        exists.check_returncode()
        temp = local.with_suffix(".pending")
        subprocess.run(
            ["scp", "-q", "linux:" + REMOTE, str(temp)], check=True, timeout=40
        )
        temp.replace(local)
    proof = read(HERE / "disk/disk-check.json")
    qualified = read(local)
    assert qualified["checkpoint"] == proof["checkpoint"] and qualified[
        "policy_sha256"
    ] == proof["selection_sha256"] == sha(HERE / "disk/disk-selection.json")
    assert (
        qualified["checked_weights_bytes"]
        == qualified["payload_bytes"]
        == proof["expected_overlay_payload_bytes"]
    )
    assert (
        qualified["native_bound_experts"]
        == qualified["count"]
        == proof["file_overlay_experts"]
        and qualified["native_checker_sha256"]
        == proof["expected_native_checker_sha256"]
    )
    assert (
        qualified["source_sha256"]
        == proof["donor_inputs_sha256"]
        == sha(HERE / "disk/donor-inputs.json")
        and qualified["rejected_resealed_donor_corruption"]
    )
    return True


def preflight():
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        folder = Path(temp)
        select(folder)
        for src in ASSETS[:3]:
            shutil.copyfile(HERE / src, folder / src)
        for src in DISK_ASSETS:
            shutil.copyfile(HERE / "disk" / src, folder / src)
        save(
            folder / "files.json",
            {name: sha(folder / name) for name in (*ASSETS, *DISK_ASSETS)},
        )
        package = sha(folder / "files.json")
        guest = ENGINE + "/memra-mel-c1-q8-adaptive-residency-" + package[:16]
        subprocess.run(
            ["instabox", "push", "rtx6000", str(folder) + "/", guest],
            check=True,
            timeout=90,
        )
        result = check_guest(guest, package)
        save(HERE / "preflight.json", result)


def run():
    if not collect_disk():
        return
    if not (HERE / "preflight.json").exists():
        preflight()
    sample = SHORT / "c1-q8-expert-residency/live-results.json"
    if not sample.exists():
        sample = SHORT / "c1-q8-expert-residency/frozen-results.json"
    collector = module("placement_collector", BASE / "reconcile.py")
    if not (HERE / "job.json").exists():
        result = read(sample)
        select(HERE)
        s = read(HERE / "control-setting.json")
        policy = "decay" if s["decay"] else "lru"
        base = result["summary"]["stock"][policy]
        expanded = result["summary"]["adaptive339"][policy]
        save(
            HERE / "scheduling-input.json",
            dict(
                source=result["source"],
                serving_route_capture="All four case histories are captured on each qualifying placement load.",
                source_sha256=sha(sample),
                baseline_native_counts_match=result[
                    "usable_as_matched_traffic_forecast"
                ],
                policy=policy,
                mean_MB_stock=base["mean_late_MB"],
                mean_MB_expanded=expanded["mean_late_MB"],
                checkpoint=result["checkpoint"],
            ),
        )
    assets = {name: HERE / name for name in ASSETS}
    assets.update({name: HERE / "disk" / name for name in DISK_ASSETS})
    collector.reconcile_lane(HERE, assets, "placement-result", "c4-error")
    job = read(HERE / "job.json")
    folder = ENGINE + "/" + Path(job["output"]).name
    if not (HERE / "composition.json").exists():
        save(HERE / "composition.json", check_guest(folder, job["package_sha256"]))
    collect_originals(HERE, job)


def collect_originals(directory, job):
    receipt = directory / "placement-result.json"
    checked = directory / "original-client-check.json"
    if not receipt.exists() or read(receipt)["phase"] != "complete" or checked.exists():
        return
    archive = directory / "original-records.tar.gz"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        root = Path(tmp)
        if not archive.exists():
            staged = root / "original-records.tar.gz"
            subprocess.run(
                [
                    "instabox",
                    "pull",
                    "rtx6000",
                    job["output"] + "/original-records.tar.gz",
                    str(staged),
                ],
                check=True,
                timeout=105,
            )
            staged.replace(archive)
        with tarfile.open(archive) as bundle:
            assert len(bundle.getmembers()) == 55 and all(
                m.isfile() for m in bundle.getmembers()
            )
            bundle.extractall(root, filter="data")
        verification = verify(root)
        assert (
            read(receipt) == dict(phase="complete", **verification)
            and verification["package_sha256"] == job["package_sha256"]
        )
        (root / "placement-run.json").replace(directory / "placement-run.json")
        save(checked, dict(archive_sha256=sha(archive), **verification))


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        if sys.argv[1:] == ["preflight"]:
            if collect_disk():
                preflight()
        elif not sys.argv[1:]:
            run()
        else:
            raise SystemExit("expected optional preflight")
