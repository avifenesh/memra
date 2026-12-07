"""Reconcile the targeted release and the sponsored short run once per wake."""
import fcntl
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent


def collect_cpu_placement(root):
    dest = root / "retained-transfer/divergence/prompt-profile"
    summary = "joint-placement-summary.json"
    raw = "joint-placement-full.json"
    if (dest / summary).exists():
        return
    folder = "bench-runs/memra-inkling2-small/residency-prompt-shards/"
    try:
        ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "linux"]
        available = subprocess.run([*ssh, "test", "-s", folder + summary], timeout=7, capture_output=True)
        if available.returncode:
            return
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            for file in (raw, summary):
                subprocess.run(["rsync", "-a", f"linux:{folder}{file}", tmp], timeout=45, check=True)
            path = Path(tmp)
            result = json.loads((path / summary).read_bytes())
            inputs = result["input_sha256"]
            for receipt in (path / raw, root / "sharding/cpu-visit-profile/serving/visit-profile.json",
                            root / "transport/native/prefill-profile.json"):
                assert hashlib.sha256(receipt.read_bytes()).hexdigest() == inputs[receipt.name]
            assert result["checkpoint"] == "16555f40a5860090da898f1bafec667a271fc402"
            assert result["groups"]["all"]["layers"] == 48 and result["groups"]["unscreened"]["layers"] == 42
            (path / raw).replace(dest / raw)
            (path / summary).replace(dest / summary)
            print(datetime.now(timezone.utc).isoformat(), "collected all 48 placement layers", flush=True)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, AssertionError) as exc:
        print(datetime.now(timezone.utc).isoformat(), "CPU placement receipt pending", repr(exc), flush=True)


def poll_ready_lanes(root):
    serving = root / "wide-decode/serving/reconcile.py"
    operator = root / "wide-decode/reconcile.py"
    lanes = (
        ("c4-q8-registered-resident/protocol-check.json", root / "c4-q8-registered-resident/reconcile_trial.py", 265, []),
        ("retained-host-packs/baseline-driver.sha256", root / "retained-host-packs/collect.py", 100, []),
        ("retained-pack-dma/cpu-build.json", root / "retained-pack-dma/reconcile_dma.py", 170, []),
        ("c4-q8-joint-shortlist/c4-joint-shortlist.json", root / "c4-q8-joint-shortlist/collect_completed_pair.py", 175, []),
        ("c4-q8-host-packs/capture-build/native.commit", root / "c4-q8-host-packs/capture-build/verify_build.py", 160, []),
        ("c4-q8-host-packs/native.commit", root / "c4-q8-host-packs/verify_build.py", 180, []),
        ("c4-q8-host-packs/dma-test-build.json", root / "c4-q8-host-packs/reconcile_trial.py", 260, []),
        ("c4-q8-gather-vector/linux-control.json", root / "c4-q8-gather-vector/reconcile.py", 200, []),
        ("c4-q8-gather-vector/worker-observer.json", root / "c4-q8-gather-vector/collect_observation.py", 90, []),
        ("c4-q8-joint-epilogues/operator-build.json", root / "c4-q8-joint-epilogues/reconcile_trial.py", 240, []),
        ("c4-q8-early-gate/protocol-check.json", root / "c4-q8-early-gate/reconcile_trial.py", 260, []),
        ("c1-q8-route-capture/protocol-check.json", root / "c1-q8-route-capture/reconcile_routes.py", 265, []),
        ("c1-q8-route-capture/route-bounds.json", root / "c1-q8-expert-residency/reconcile.py", 150, []),
        ("c1-q8-adaptive-residency/serving-protocol.json", root / "c1-q8-adaptive-residency/reconcile.py", 245, []),
        ("c4-q8-residency-frontier/disk/disk-check.json", root / "c4-q8-residency-frontier/reconcile.py", 115, []),
        ("c4-q8-residency-frontier/disk/disk-qualified.json", root / "c4-q8-residency-frontier/serve_solo.py", 265, []),
        ("c4-q8-residency-frontier/joint-680/preflight.json", root / "c4-q8-residency-frontier/joint-680/serve.py", 270, []),
        ("c4-q8-residency-frontier/joint-339-disk/recovery.json", root / "c4-q8-residency-frontier/joint-339-disk/recover.py", 270, []),
        ("c1-q8-visit-decay/protocol-check.json", root / "c1-q8-visit-decay/reconcile.py", 245, []),
        ("c1-q8-solo-projections/native.commit", root / "c1-q8-solo-projections/verify_build.py", 135, []),
        ("c1-q8-solo-projections/cache-build.json", root / "c1-q8-solo-projections/reconcile.py", 230, []),
        ("c1-q8-solo-projections/http-verification.json", root / "c1-q8-solo-projections/collect_originals.py", 160, []),
        ("c1-q8-segmented-projections/protocol-check.json", root / "c1-q8-segmented-projections/reconcile.py", 180, []),
        ("c4-q8-joint-shortlist/http-verification.json", root / "c4-q8-joint-resident/reconcile_trial.py", 230, []),
        ("c4-q8-joint-resident/native.commit", root / "c4-q8-joint-resident/verify_build.py", 135, []),
        ("c4-q8-resident-first/job.json", root / "c4-q8-grouped-retained/collect_pairs.py", 140, [str(root / "c4-q8-resident-first"), "c4-resident-first.json"]),
        ("c4-q8-resident-first/c4-resident-first.json", root / "c4-q8-resident-first/verify_capture.py", 180, []),
        ("kv-c4-k8v5/extent-backing/sample-verification.json", root / "kv-c4-k8v5/extent-backing/collect.py", 24, []),
        ("kv-c4-k8v5/job.json", root / "kv-c4-k8v5/live_timings.py", 60, []),
        ("kv-c4-k8v5/armed.json", root / "kv-c4-k8v5/reconcile.py", 230, []),
        ("c4-cold-expert-backing/protocol-check.json", root / "c4-cold-expert-backing/reconcile_cold.py", 200, []),
        ("kv-c4-k8v5/kv-serving.json", root / "kv-c4-k8v5/kv8v5-fold-profile/reconcile_fold.py", 120, []),
        ("kv-c4-k8v5/kv8v5-fold-candidate/build.json", root / "kv-c4-k8v5/kv8v5-fold-candidate/reconcile_candidate.py", 120, []),
        ("c4-q5-fold-projections/protocol-check.json", root / "c4-q5-fold-projections/reconcile_projections.py", 230, []),
        ("c4-q8-scaling/protocol-check.json", root / "c4-q8-scaling/reconcile_scaling.py", 230, []),
        ("c4-q8-projections/protocol-check.json", root / "c4-q8-projections/reconcile_projections.py", 230, []),
        ("c1-q8-trace/protocol-check.json", root / "c1-q8-trace/reconcile_trace.py", 230, []),
        ("c1-q8-segmented/protocol-check.json", root / "c1-q8-segmented/reconcile_segmented.py", 230, []),
        ("c1-q8-combined/protocol-check.json", root / "c1-q8-combined/reconcile_combined.py", 230, []),
        ("c4-q8-combined/protocol-check.json", root / "c4-q8-combined/reconcile.py", 230, []),
        ("c4-q8-register-projections/deployment.json", root / "c4-q8-register-projections/reconcile.py", 230, []),
        ("c4-q8-register-projections/four-row.json", root / "c4-q8-register-projections/selection.py", 30, []),
        ("c1-q8-gemv-vector/solo-gemv.json", root / "c1-q8-gemv-vector/selection.py", 30, []),
        ("c1-q8-gemv-vector/deployment.json", root / "c1-q8-gemv-vector/reconcile.py", 230, []),
        ("c1-q8-gemv/deployment.json", root / "c1-q8-gemv/reconcile.py", 230, []),
        ("c1-q8-router/cache-build.json", root / "c1-q8-router/reconcile_router_choice.py", 230, []),
        ("c4-q8-expert-products/cache-build.json", root / "c4-q8-expert-products/reconcile_products.py", 230, []),
        ("c4-q8-grouped-retained/cache-build.json", root / "c4-q8-grouped-retained/reconcile_grouped.py", 230, []),
        ("c4-q8-plane-uploads/job.json", root / "c4-q8-plane-uploads/reconcile.py", 180, []),
        ("expert-product-layout/job.json", root / "expert-product-layout/reconcile.py", 180, []),
        ("expert-product-layout/serving-widths/sponsor-check.json", root / "expert-product-layout/serving-widths/reconcile.py", 245, []),
        ("c4-q8-joint-shortlist/native.commit", root / "c4-q8-joint-shortlist/collect_build.py", 130, []),
        ("c4-q8-joint-shortlist/protocol-check.json", root / "c4-q8-joint-shortlist/reconcile.py", 230, []),
        ("c4-q8-grouped-retained/job.json", root / "c4-q8-grouped-retained/collect_pairs.py", 150, []),
        ("c4-q8-grouped-retained/c4-grouped-retained.json", root / "c4-q8-grouped-retained/verify_activity.py", 200, []),
        ("c4-q8-adaptive-residency/composition.json", root / "c4-q8-adaptive-residency/reconcile_residency.py", 230, []),
        ("c4-q8-resident-first/cache-build.json", root / "c4-q8-resident-first/reconcile_resident.py", 230, []),
        ("c4-q8-retention/protocol-check.json", root / "c4-q8-retention/reconcile_retention.py", 230, []),
        ("c4-q8-transfer/protocol-check.json", root / "c4-q8-transfer/reconcile_transfer.py", 230, []),
        ("c4-q8-pinned-retained/cache-build.json", root / "c4-q8-pinned-retained/reconcile_pinned.py", 230, []),
        ("c4-q8-residual-projections/protocol-check.json", root / "c4-q8-residual-projections/reconcile_residual.py", 230, []),
        ("c4-q8-cpu-shards/linux-qualification.json", root / "c4-q8-cpu-shards/reconcile_cpu.py", 230, []),
        ("c4-q8-cpu-shards/layer-traffic.json", root / "c4-q8-cpu-shards/overlap_bounds.py", 12, []),
        ("c4-q8-cpu-shards/trace-parser-check.json", root / "c4-q8-cpu-shards/collect_windows.py", 220, []),
        ("device-read-bandwidth/compile-check.json", root / "device-read-bandwidth/reconcile.py", 150, []),
        ("c4-q8-scaling/target-budget.json", root / "c4-q8-scaling/measured_limits.py", 12, []),
        ("c4-cold-router/protocol-check.json", root / "c4-cold-router/reconcile_router.py", 230, []),
        ("kv-c4-k8v5/kv-serving.json", root / "c4-shard-backing/reconcile_shard.py", 230, []),
        ("kv-c4-k8v5/kv-serving.json", root / "c4-deferred-retained/reconcile_deferred.py", 230, []),
        ("kv-c4-k8v5/slot-placement/restored/replay.json", root / "c4-restored-slots/reconcile_slots.py", 230, []),
        ("kv-c4-k8v5/job.json", root / "c4-deferred-retained/telemetry.py", 150, []),
        ("c4-deferred-retained/job.json", root / "c4-decayed-retention/reconcile_decayed.py", 230, []),
        ("c4-shard-backing/job.json", root / "c4-fixed-residency/reconcile_fixed.py", 230, []),
        ("narrow-columns/native-grouped/job.json", operator, 100, ["--native-grouped"]),
        ("narrow-columns/native-grouped/serving/armed.json", serving, 260, ["--grouped-rows-serving"]),
        ("retained-transfer/divergence/native-visits/native-homes/backed-slots/comparison.json", operator, 230, ["--backed-slots"]),
        ("retained-transfer/divergence/native-visits/native-homes/serving-77/serving-protocol.json", operator, 230, ["--serving-77"]),
        ("retained-transfer/divergence/native-visits/native-homes/retained-overlap/visit-release.json", operator, 230, ["--deferred-retained"]),
        ("retained-transfer/divergence/native-visits/native-homes/scale-upload/protocol.json", operator, 160, ["--scale-upload"]),
        ("retained-transfer/divergence/native-visits/native-homes/shard-pair/serving-protocol.json", operator, 230, ["--shard-pair"]),
        ("retained-transfer/divergence/native-visits/native-homes/build.json", operator, 210, ["--owned-homes"]),
        ("sharding/cpu-visit-profile/serving/armed.json", serving, 420, ["--cpu-visit-profile-serving"]),
        ("full-burst/job.json", serving, 260, ["--full-burst"]),
        ("narrow-columns/job.json", operator, 100, ["--narrow-columns"]),
        ("projection-shapes/job.json", operator, 100, ["--projection-shapes"]),
        ("ragged-attention/job.json", operator, 100, ["--ragged-attention"]),
        # Collect historical guest jobs before submitting the remaining operator trials.
        ("small-row/native/armed.json", serving, 260, ["--small-bf16"]),
        ("retained-transfer/armed.json", serving, 260, ["--retained-transfer"]),
        ("narrow-columns/armed.json", operator, 260, ["--narrow-columns", "--submit"]),
        ("sharding/host-schedule/serving/armed.json", serving, 260, ["--host-schedule-serving"]),
        ("sharding/expert-reuse/serving/armed.json", serving, 260, ["--expert-reuse-serving"]),
        ("sharding/full-prompt-cpu/serving/armed.json", serving, 260, ["--buffered-host-serving"]),
        ("sharding/cpu-column-span/serving/armed.json", serving, 260, ["--cpu-column-span-serving"]),
        ("sharding/cpu-state-windows/serving/armed.json", serving, 260, ["--cpu-state-windows-serving"]),
        ("sharding/cpu-multirow-panels/serving/armed.json", serving, 260, ["--cpu-multirow-panels-serving"]),
        ("weight-load16/armed.json", operator, 260, ["--weight-load16", "--submit"]),
        ("weight-load16/serving/armed.json", serving, 260, ["--weight-load16-serving"]),
        ("grouped-tiles/armed.json", serving, 260, ["--grouped-tiles-serving"]),
        ("ragged-attention/serving/armed.json", serving, 260, ["--joint-attention-serving"]),
        ("layer-prefill/armed.json", serving, 260, ["--compact-ranks"]),
        ("transport/critical-path/replay.json", root / "transport/critical-path/collect_trace.py", 110, []),
        ("wide-groups/armed.json", operator, 260, ["--wide-groups", "--submit"]),
        ("sharding/host-batches/armed.json", operator, 260, ["--host-batches", "--submit"]),
        ("sharding/host-schedule/armed.json", operator, 260, ["--host-schedule", "--submit"]),
        ("conv-rows/armed.json", operator, 260, ["--conv-rows", "--submit"]),
        ("shared-padding/armed.json", operator, 260, ["--shared-padding", "--submit"]),
        ("shared-padding/serving/armed.json", serving, 260, ["--shared-layout-serving"]),
        ("conv-rows/serving/armed.json", serving, 260, ["--conv-rows-serving"]),
    )
    for marker, script, timeout, flags in lanes:
        if script.parent.name.startswith("c4-") and (script.parent / "superseded.json").is_file() and script.name != "telemetry.py":
            continue
        if not (root / marker).is_file():
            continue
        if marker == "narrow-columns/armed.json" and (root / "narrow-columns/job.json").is_file():
            continue
        try:
            run = subprocess.run([sys.executable, script, *flags], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(datetime.now(timezone.utc).isoformat(), marker, "collector timed out", flush=True)
            continue
        if run.stdout:
            print(run.stdout.rstrip(), flush=True)
        if run.returncode:
            print(datetime.now(timezone.utc).isoformat(), marker, "collector exit", run.returncode, flush=True)
            if "host_unavailable: machine unreachable" in run.stdout:
                return False
    return True


def collect_solo_placement(root):
    dest = root / "retained-transfer/divergence/prompt-profile"
    if not (dest / "joint-placement-summary.json").is_file() or not (dest / "cohort-placement.json").is_file():
        return
    for size in (145, 1044):
        name = f"joint-placement-solo{size}.json"
        if (dest / name).exists():
            continue
        remote = f"bench-runs/memra-inkling2-small/residency-prompt-shards/{name}"
        try:
            census = json.loads((dest / "cohort-placement.json").read_bytes())
            ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "linux"]
            if subprocess.run([*ssh, "test", "-s", remote], timeout=7, capture_output=True).returncode:
                return
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                subprocess.run(["rsync", "-a", f"linux:{remote}", tmp], timeout=45, check=True)
                path = Path(tmp) / name
                study = json.loads(path.read_bytes())
                expected = next(c for c in census["cohorts"] if c["users"] == 1 and c["input_rows"] == size)
                assert study["cohort"] == expected and study["visit_profile_sha256"] == census["visit_profile_sha256"]
                assert study["checkpoint"] == census["checkpoint"] and [l["layer"] for l in study["layers"]] == list(range(48))
                for arm, (uses, _) in study["arms"].items():
                    for k in ("host_pairs", "wire_bytes", "weight_bytes"):
                        assert study["totals"][arm][k] == expected["caps"][str(uses)][k]
                path.replace(dest / name)
                print(datetime.now(timezone.utc).isoformat(), "collected single-user placement", size, flush=True)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration, AssertionError) as exc:
            print(datetime.now(timezone.utc).isoformat(), "single-user placement pending", size, repr(exc), flush=True)
            return


def collect_device_gather(root, tiers=False):
    directory = root / "retained-transfer/divergence/prompt-profile"
    output = directory / ("device-grant-tier-gather.json" if tiers else "device-grant-gather.json")
    ledger = directory / "device-grant-traffic.json"
    pricing = directory / "device-grant-registration.json"
    if output.is_file() or not ledger.is_file() or (tiers and not pricing.is_file()):
        return
    remote = "bench-runs/memra-inkling2-small/residency-prompt-shards/" + output.name
    try:
        probe = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "linux",
                                "test", "-s", remote], timeout=7, capture_output=True)
        if probe.returncode:
            return
        with tempfile.TemporaryDirectory(dir=directory) as work:
            subprocess.run(["rsync", "-a", "linux:" + remote, work], timeout=45, check=True)
            candidate = Path(work) / output.name
            trial = json.loads(candidate.read_bytes())
            traffic = json.loads(ledger.read_bytes())
            assert trial["ledger_sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()
            assert trial["checkpoint"] == traffic["checkpoint"]
            if tiers:
                tier_costs = json.loads(pricing.read_bytes())
                assert trial["registration_price_sha256"] == hashlib.sha256(pricing.read_bytes()).hexdigest()
                assert tier_costs["ledger_sha256"] == trial["ledger_sha256"]
            assert [layer["layer"] for layer in trial["layers"]] == list(range(48))
            assert trial["clean_pairs"] == sum(len(row["clean"]) for row in trial["layers"])
            for row in trial["layers"]:
                for arm, (layout, policy, registration) in trial["arms"].items():
                    expected = traffic["results"][layout][policy]["layers"][row["layer"]]["grants"]
                    if tiers:
                        expected = [tier_costs["layers"][row["layer"]][registration]]
                    key = "wire_bytes" if registration == "control" else "staged_bytes"
                    assert [r["staged_bytes"] for r in row["proof"][arm]] == [e[key] for e in expected]
            candidate.replace(output)
            print(datetime.now(timezone.utc).isoformat(), "collected device-only host gather", flush=True)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, AssertionError) as exc:
        print(datetime.now(timezone.utc).isoformat(), "device-only gather collection pending", repr(exc), flush=True)


if __name__=='__main__':
    with (HERE/'dispatch.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        # A slow artifact upload must leave the live GPU result collectors available.
        cache = HERE / "sharding/wave-cache"
        for policy_dir in (cache, HERE / "retained-transfer/divergence/native-visits/native-homes/backed-slots"):
            if (policy_dir / "variant-plan.json").is_file() and not (policy_dir / "delta-publication.json").is_file():
                with (policy_dir / "publication.log").open("a") as publication_log:
                    subprocess.Popen([sys.executable, cache / "publish_deltas.py", policy_dir], stdin=subprocess.DEVNULL,
                                     stdout=publication_log, stderr=publication_log, start_new_session=True)
        collect_cpu_placement(HERE)
        collect_solo_placement(HERE)
        collect_device_gather(HERE)
        collect_device_gather(HERE, tiers=True)
        # Collect already submitted jobs before polling historical campaigns. A brief
        # return of guest connectivity can then preserve a newly written measurement.
        if not poll_ready_lanes(HERE):
            raise SystemExit(75)
        subprocess.run([sys.executable,HERE/'stop_pilot.py'],check=True,timeout=110)
        subprocess.run([sys.executable,HERE/'launch.py'],check=True,timeout=150)
        subprocess.run([sys.executable,HERE/'queue_profile.py'],check=True,timeout=150)
        subprocess.run([sys.executable,HERE/'joint-decode/reconcile.py'],check=True,timeout=100)
        subprocess.run([sys.executable,HERE/'transport/reconcile.py'],check=True,timeout=100)
        subprocess.run([sys.executable,HERE/'wide-decode/reconcile.py'],check=True,timeout=260)
        if (HERE / 'small-row/job.json').is_file():
            subprocess.run([sys.executable, HERE / 'wide-decode/reconcile.py', '--small-row'], check=True, timeout=100)
        if (HERE / 'transport/native/armed.json').is_file():
            subprocess.run([sys.executable, HERE / 'wide-decode/serving/reconcile.py', '--gather'], check=True, timeout=260)
        if (HERE / 'full-burst/armed.json').is_file() and not (HERE / 'full-burst/job.json').is_file():
            subprocess.run([sys.executable, HERE / 'wide-decode/serving/reconcile.py', '--full-burst'], check=True, timeout=260)
