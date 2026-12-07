"""Exercise placement collection using archived Layby traffic and the measured observer controls."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from verify import HERE, SHORT, verify


def read(path):
    return json.loads(path.read_bytes())


def check(disk=HERE.parent / "disk"):
    parent = SHORT / "c4-q8-joint-shortlist"
    source = parent / "verified-client-records.tar.gz"
    original = read(parent / "http-verification.json")
    assert sha256(source.read_bytes()).hexdigest() == original["archive_sha256"]
    proof = read(disk / "disk-check.json")
    candidate = read(disk / "disk-qualified.json")
    stock = read(SHORT / "kv-c4-k8v5/kv-serving.json")["arms"]["q8"]
    base_overlay = read(SHORT / "kv-c4-k8v5/extent-backing/full-verification.json")
    package = "fixture"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with tarfile.open(source) as data:
            data.extractall(folder, filter="data")
        run = read(folder / "report.json")
        selected = "joint_shortlist_decay"
        key = "joint-to-" + selected
        q = run["quality"][selected]
        report = dict(
            phase="complete",
            package_sha256=package,
            checkpoint=proof["checkpoint"],
            cache="q8",
            serving_control=dict(arm=selected),
            loads=[],
            quality_preserved=True,
            comparisons=[],
        )
        for i, arm in enumerate(("control", "expanded", "control")):
            treated = arm == "expanded"
            directory = f"model-{i}"
            rounds = []
            for n, old in enumerate(run["trials"][key]["rounds"][1:3], 1):
                s = deepcopy(old)
                shutil.copytree(
                    folder / key / f"projection-{n + 2}-{selected}",
                    folder / directory / f"http-{n}",
                )
                s.update(arm=arm, exact_paths=s["matched_ids"])
                cpu = s["late_cpu"]
                assert len(cpu["task_deltas"]) == 1
                cpu.update(gather_worker_count=0, gather_worker_cores=None)
                if treated:
                    # Exercise positive worker arithmetic with the separately recorded four-thread Linux fixture.
                    observed = read(SHORT / "c4-q8-gather-vector/worker-observer.json")[
                        "cases"
                    ]["created_after_load"]
                    for field in (
                        "task_deltas",
                        "wall_ns",
                        "gather_worker_cores",
                        "gather_worker_count",
                        "process_cores",
                        "ticks_per_second",
                    ):
                        cpu[field] = observed[field]
                rounds.append(s)
            heads = q["heads"]
            quality = dict(
                exact_heads=28,
                uncertain_heads=10,
                exact_uncertain_heads=10,
                matched_natural_paths=True,
                matched_64_token_paths=True,
                preserved=True,
            )
            marks = [
                dict(s, arm=arm)
                for s in run["activity"]["steps"]
                if s["arm"] == selected
            ]
            report["loads"].append(
                dict(
                    arm=arm,
                    order=i,
                    directory=directory,
                    rounds=rounds,
                    quality=quality,
                    heads=heads,
                    grades=q["answer_grades"],
                    ready=dict(
                        stock["ready"],
                        fixed_experts=6614 - proof["extra_slots"] if treated else 6614,
                    ),
                    activity=dict(steps=marks),
                    overlay=candidate if treated else base_overlay,
                    policy_sha256=proof["native_policy_sha256"] if treated else "stock",
                    placement_sha256=proof[
                        "candidate_placement_sha256"
                        if treated
                        else "source_placement_sha256"
                    ],
                )
            )
        for i in (0, 2):
            report["comparisons"].extend(
                [
                    dict(
                        control_order=i,
                        aggregate_speedup=1,
                        ttft_change_s=0,
                        late_H2D_saved_bytes=0,
                        end_to_end_speedup=1,
                    )
                    for _ in (1, 2)
                ]
            )
        ok = verify(folder, report, stock, proof, package)
        assert ok["quality_preserved"] and not ok["faster_in_every_comparison"]
        assert (
            all(r["matched_grant"] for r in ok["matched_activity"])
            and ok["verified_client_turns"] == 24
        )
        rejected = []
        for label, mutate in (
            (
                "counter",
                lambda r: r["loads"][1]["rounds"][0]["decode_profile"][-1][
                    "counters"
                ].update(expert_upload_bytes=0),
            ),
            (
                "worker_count",
                lambda r: r["loads"][1]["rounds"][0]["late_cpu"].update(
                    gather_worker_count=3
                ),
            ),
            ("ttft", lambda r: r["loads"][0]["rounds"][0].update(ttft_p50_s=2.0)),
            (
                "uncertain_head",
                lambda r: r["loads"][1]["heads"][
                    next(
                        k
                        for k, v in stock["heads"].items()
                        if v["control_top_probability"] <= 0.9
                    )
                ].update(sha256="changed"),
            ),
        ):
            wrong = deepcopy(report)
            mutate(wrong)
            try:
                verify(folder, wrong, stock, proof, package)
            except AssertionError:
                rejected.append(label)
            else:
                raise AssertionError(label)
    return dict(
        archive_sha256=original["archive_sha256"],
        verifier_sha256=sha256((HERE / "verify.py").read_bytes()).hexdigest(),
        historical_bursts=2,
        reconstructed_loads=3,
        checked_late_grants=180,
        negative_cases=rejected,
        scope="Reuses two original four-client bursts per simulated load. Positive worker counters are taken from a separate CPU control. No candidate performance is implied.",
    )


if __name__ == "__main__":
    (HERE / "receipt-protocol.json").write_text(json.dumps(check(), indent=2) + "\n")
