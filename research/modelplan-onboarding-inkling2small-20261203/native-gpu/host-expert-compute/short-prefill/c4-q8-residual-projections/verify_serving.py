"""Recalculate the two projection crossovers from the sponsored client timestamps."""

from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_burst(model, directory, row, control):
    path = directory / "http-result.json"
    raw = json.loads(path.read_bytes())
    assert sha(path) == row["http_result_sha256"] and sha(directory / "http-workload.json") == row["workload_sha256"]
    assert sha(directory / "turns.jsonl") == raw["client_turns_sha256"]
    assert raw["physical_slots"] == raw["client_peak_inflight"] == row["peak_clients"] == 4
    assert row["full_width_continuation_steps"] == 30 and len(raw["users"]) == 4 and raw["output_tokens"] == 64
    events = [json.loads(line) for line in (directory / "turns.jsonl").read_text().splitlines()]
    sent = {e["session"]: e["sent"] for e in events if "session" in e}
    assert sent.keys() == raw["users"].keys() == control.keys()
    ids = {case: user["ids"] for case, user in raw["users"].items()}
    assert ids == row["generated_ids"] and all(len(v) == 64 for v in ids.values())
    assert (ids == control) == row["matched_ids"]
    arrivals = {case: u["client_arrivals_s"] for case, u in raw["users"].items()}
    assert all(len(ts) == 64 and ts == sorted(ts) for ts in arrivals.values())
    start = min(sent[k] + ts[33] for k, ts in arrivals.items())
    finish = max(sent[k] + ts[63] for k, ts in arrivals.items())
    metrics = dict(continuation_aggregate_tok_s=120 / (finish - start),
                   continuation_median_tok_s_user=median(30 / (ts[63] - ts[33]) for ts in arrivals.values()),
                   ttft_p50_s=median(ts[0] for ts in arrivals.values()))
    assert all(isclose(value, row[name], rel_tol=1e-9) for name, value in metrics.items())
    return dict(path=str(path.relative_to(model)), sha256=row["http_result_sha256"], arm=row["arm"],
                matched_tokens=ids == control, peak_clients=4, **metrics)


def verify(root, pinned, package, report_name="c4-cold-router.json"):
    report_path = root / report_name
    report = json.loads(report_path.read_bytes())
    reference = json.loads(pinned.read_bytes())
    assert report["phase"] == "complete" and report["package_sha256"] == package
    assert report["checkpoint"] == reference["checkpoint"] and report["gpu"] == reference["gpu"]
    control = reference["trial"]["rounds"][0]["generated_ids"]
    grades = reference["trial"]["answer_grades"]["cases"]
    model = root / report["directory"]
    bursts = []
    if report_name == "c4-transfer.json":
        assert report["measured_quality_preserved"]
        trial = report["trial"]
        assert trial["exact_heads"] == 28 and trial["identical_answer_paths"] and trial["answer_grades"]["cases"] == grades
        arms = list(report["transfer_modes"])
        assert len(arms) == 2
        comparisons = [(model, *arms, trial)]
    else:
        comparisons = [(model / f"{before}-to-{after}", before, after, report["trials"][after])
                       for before, after in report["timed_pairs"]]
    for folder, before, after, trial in comparisons:
        assert trial["phase"] == "complete" and [r["arm"] for r in trial["rounds"]] == [before, after, after, before]
        for i, row in enumerate(trial["rounds"], start=2):
            bursts.append(verify_burst(model, folder / f"projection-{i}-{row['arm']}", row, control))
    assert len(bursts) == (4 if report_name == "c4-transfer.json" else 8)
    if report_name == "c4-transfer.json":
        assert all(burst["matched_tokens"] for burst in bursts)
    for arm, quality in report.get("quality", {}).items():
        compare = [r for r in bursts if r["arm"] == arm]
        assert all(r["matched_tokens"] for r in compare) == quality["exact_http_paths"]
        assert (quality["answer_grades"]["cases"] == grades) == quality["exact_answer_paths"]
    digest = None
    if "activity" in report["trace"]:
        digest = sha(model / "activity.tsv")
        assert digest == report["trace"]["activity"]["activity_sha256"]
        assert len(report["trace"]["activity"]["steps"]) == 6
    return dict(package_sha256=package, report_sha256=sha(report_path), pinned_reference_sha256=sha(pinned),
                raw_http=bursts, device_activity_sha256=digest)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]), indent=2))
