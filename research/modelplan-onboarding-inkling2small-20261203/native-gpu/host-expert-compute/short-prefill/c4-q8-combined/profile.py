"""Attribute the completed projection and retention crossovers and pair their marked traffic with the joint winner."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def authenticated(folder, name):
    path = folder / name
    receipt = read(folder / "http-verification.json")
    assert receipt["report_sha256"] == sha(path) and receipt["archive_sha256"] == sha(
        folder / "verified-client-records.tar.gz"
    )
    report = read(path)
    assert (
        report["phase"] == "complete"
        and report["package_sha256"] == receipt["package_sha256"]
    )
    return report, receipt


def mean_work(rows):
    late = [g["counters"] for row in rows for g in row["decode_profile"][-30:]]
    assert len(late) == 30 * len(rows)
    result = {
        k: mean(c[k] for c in late) / d
        for k, d in (
            ("expert_upload_bytes", 1e9),
            ("gathered_upload_bytes", 1e9),
            ("pinned_retained_bytes", 1e9),
            ("gathered_prepare_ns", 1e6),
            ("pinned_retained_prepare_ns", 1e6),
        )
    }
    return dict(
        late_grants=len(late),
        mean_expert_GB=result["expert_upload_bytes"],
        mean_gathered_GB=result["gathered_upload_bytes"],
        mean_retained_GB=result["pinned_retained_bytes"],
        mean_cpu_gather_ms=result["gathered_prepare_ns"],
        mean_cpu_retained_ms=result["pinned_retained_prepare_ns"],
        mean_process_cores=mean(r["late_cpu"]["process_cores"] for r in rows),
        per_worker_intervals_available=all(
            len(r["late_cpu"]["task_deltas"]) > 1 for r in rows
        ),
    )


def compare_marks(current, future):
    assert len(current) == len(future) == 2
    rows = []
    for a, b in zip(current, future, strict=True):
        assert all(
            a[k] == b[k] for k in ("position", "input", "output", "starting_positions")
        )
        same = [
            k
            for k in (
                "expert_upload_bytes",
                "expert_cache_hits",
                "expert_cache_misses",
                "gathered_upload_bytes",
                "pinned_retained_bytes",
            )
            if a["counters"].get(k, 0) == b["counters"].get(k, 0)
        ]
        result = dict(position=a["position"], equal_work_fields=same)
        for k in ("wall_ms", "kernel_ms", "h2d_outside_kernels_ms", "idle_ms"):
            result[k + "_saved"] = a[k] - b[k]
        result["expert_GB_saved"] = (
            a["counters"]["expert_upload_bytes"] - b["counters"]["expert_upload_bytes"]
        ) / 1e9
        result["pageable_GB_saved"] = (
            sum(
                x["bytes"]
                for x in a["h2d_by_stream_and_source"]
                if x["source"] == "pageable"
            )
            / 1e9
            - sum(
                x["bytes"]
                for x in b["h2d_by_stream_and_source"]
                if x["source"] == "pageable"
            )
            / 1e9
        )
        rows.append(result)
    return rows


def analyze():
    current, receipts = authenticated(HERE, "c4-combined.json")
    prior, verified = authenticated(
        SHORT / "c4-q8-joint-shortlist", "c4-joint-shortlist.json"
    )
    assert (
        current["gpu"] == prior["gpu"] and current["checkpoint"] == prior["checkpoint"]
    )
    pairs = {}
    profiles = {}
    marks = {}
    for report in (current, prior):
        for arm in report["quality"]:
            rounds = [
                r
                for t in report["trials"].values()
                for r in t["rounds"]
                if r["arm"] == arm
            ]
            assert len(rounds) == 4
            profiles[arm] = mean_work(rounds)
            marks[arm] = sorted(
                (s for s in report["activity"]["steps"] if s["arm"] == arm),
                key=lambda s: s["position"],
            )
    for a, b in current["timed_pairs"]:
        key = "-to-".join((a, b))
        rows = receipts["raw_http"][key]
        assert len(rows) == 4 and all(r["matched_tokens"] for r in rows)
        paired = [
            dict(
                control_tok_s=rows[i]["continuation_aggregate_tok_s"],
                candidate_tok_s=rows[j]["continuation_aggregate_tok_s"],
                client_ms_per_four_tokens_saved=4000
                / rows[i]["continuation_aggregate_tok_s"]
                - 4000 / rows[j]["continuation_aggregate_tok_s"],
                ttft_change_s=rows[j]["ttft_p50_s"] - rows[i]["ttft_p50_s"],
            )
            for i, j in ((0, 1), (3, 2))
        ]
        pairs[key] = dict(client=paired, cupti=compare_marks(marks[a], marks[b]))
    cross = compare_marks(marks["eight_pinned_decay"], marks["joint_shortlist_decay"])
    # The two independently recorded real trajectories have identical complete host schedules.
    sample = current["trials"]["six_pinned-to-eight_pinned_decay"]["rounds"][1]
    ref = prior["trials"]["joint-to-joint_shortlist_decay"]["rounds"][1]
    keys = (
        "expert_upload_bytes",
        "expert_cache_hits",
        "expert_cache_misses",
        "gathered_upload_bytes",
        "pinned_retained_bytes",
    )
    equal = sum(
        g["positions"] == h["positions"]
        and all(g["counters"].get(k, 0) == h["counters"].get(k, 0) for k in keys)
        for g, h in zip(sample["decode_profile"], ref["decode_profile"], strict=True)
    )
    return dict(
        checkpoint=current["checkpoint"],
        report_sha256=receipts["report_sha256"],
        prior_sha256=verified["report_sha256"],
        pairs=pairs,
        work=profiles,
        across_releases_matched_native_grants=equal,
        across_releases_marked_steps=cross,
        scope="Direct client comparisons use two counterbalanced pairs, 30 late grants per burst, and an independent quality and raw SSE check. CUDA attribution uses separate reruns at positions 34 and 36. Cross-release differences are paired observations of two engine configurations. CPU preparation can overlap GPU execution.",
    )


if __name__ == "__main__":
    data = analyze()
    (HERE / "paired-profile.json").write_text(json.dumps(data, indent=2) + "\n")
    print(
        data["across_releases_matched_native_grants"],
        "of 63 grants reproduce the previous winner's native schedule",
    )
