"""Submit the cumulative decoder and collect original GPU and four-client receipts."""
import fcntl
from hashlib import file_digest
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-joint-shortlist"))
from collect_build import collect
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module
sys.path.insert(0, str(SHORT / "c4-q8-joint-resident"))
from select_control import select_control

ANCESTORS = ("c4-q8-joint-resident", "c1-q8-solo-projections", "c4-q8-host-packs",
             "c4-q8-host-packs/capture-build", "c4-q8-gather-vector")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def prepare():
    parent = SHORT / "c4-q8-joint-shortlist"
    baseline = parent / "c4-joint-shortlist.json"
    verified = read(parent / "http-verification.json")
    selected = select_control(verified)
    report = read(baseline)
    assert digest(baseline) == verified["report_sha256"] and report["quality"][selected["arm"]]["measured_quality_preserved"]
    protocol = read(HERE / "protocol-check.json")
    assert protocol["baseline_sha256"] == digest(baseline) and protocol["driver_sha256"] == digest(HERE / "focused_serving.py")
    tip = report["build"]["native_commit"]
    records = []
    for folder in ANCESTORS:
        receipt = read(SHORT / folder / "cache-build.json")
        assert tip == receipt["parent_commit"]
        tip = receipt["native_commit"]
        records.append(dict(parent_commit=receipt["parent_commit"], native_commit=tip,
                            native_patch_sha256=digest(SHORT / folder / "native.patch")))
        assert records[-1]["native_patch_sha256"] == receipt["digests"]["native.patch"]
    probe = read(HERE / "operator-build.json")
    commit = (HERE / "native.commit").read_text().strip()
    assert probe["joint"]["commit"] == commit and probe["scalar"]["commit"] == tip
    for arm in ("scalar", "joint"):
        assert digest(HERE / (arm + ".so")) == probe[arm]["binary_sha256"]
    pending = HERE / "native-lineage.pending"
    pending.write_text(json.dumps(records, indent=2) + "\n")
    pending.replace(HERE / "native-lineage.json")
    collect(HERE, "bench-runs/memra-inkling2-small/kv-precision/c4-q8-joint-epilogues",
            "/home/avifenesh/projects/inference/memra-inkling2-joint-epilogues", commit, tip,
            ("accepts_real_c8_full_context_and_rejects_ineligible_requests",))
    if not (HERE / "cache-build.json").is_file():
        return
    build = read(HERE / "cache-build.json")
    assert all(digest(HERE / name) == value for name, value in build["digests"].items())
    assets = {name: HERE / name for name in ("run.py", "focused_serving.py", "cache-build.json", "visit-retention.native",
              "operator-build.json", "native-lineage.json", "joint.so", "scalar.so", "gpu_check.py")}
    assets.update({"capture.json": SHORT / "conv-rows/capture.json", "captured.npz": SHORT / "conv-rows/captured.npz",
                   "late_cpu.py": SHORT / "c4-q8-gather-vector/late_cpu.py",
                   "select_control.py": SHORT / "c4-q8-joint-resident/select_control.py",
                   "pinned-result.json": SHORT / "c4-q8-pinned-retained/c4-transfer.json", "joint-parent.json": baseline,
                   "joint-parent-http.json": parent / "http-verification.json",
                   "heldout_http.py": SHORT / "c4-q8-grouped-retained/heldout_http.py",
                   "eight-projections.json": SHORT / "c4-q8-residual-projections/c4-cold-router.json"})
    return assets


def run():
    assets = prepare()
    if assets is None:
        return
    collector = module("epilogue_collector", BASE / "reconcile.py")
    collector.reconcile_lane(HERE, assets, "c4-joint-epilogues", "c4-error")
    job = read(HERE / "job.json")
    if not (HERE / "gpu-check.json").is_file():
        rows = collector.guest_rows(job["output"], ("gpu-check",))
        if "gpu-check" in rows:
            proof = rows["gpu-check"]
            assert proof["package_sha256"] == job["package_sha256"]
            assert proof["receipts"] == read(HERE / "operator-build.json")
            assert proof["cases"] == dict(heads=12, convolution=144)
            collector.save(HERE, "gpu-check", proof)
    if not (HERE / "grouped-joint_epilogues-verified.json").is_file():
        sys.path.insert(0, str(SHORT / "c4-q8-grouped-retained"))
        from collect_pairs import main as collect_http
        collect_http(HERE, "c4-joint-epilogues.json")


if __name__ == "__main__":
    with (HERE / "trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        run()
