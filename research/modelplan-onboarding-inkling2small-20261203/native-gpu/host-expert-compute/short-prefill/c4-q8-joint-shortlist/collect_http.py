"""Recalculate each crossover from the original client arrivals and prior Q8 reference."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-residual-projections"))
from verify_serving import sha, verify_burst

ARCHIVE = "verified-client-records.tar.gz"
GUEST = """
import json, os, pathlib, sys, tarfile, tempfile
out = pathlib.Path(sys.argv[1])
report = json.loads((out / sys.argv[4]).read_bytes())
assert report["phase"] == "complete" and report["package_sha256"] == sys.argv[2]
with tempfile.NamedTemporaryFile(dir=out, delete=False) as file:
    with tarfile.open(fileobj=file, mode="w:gz") as archive:
        archive.add(out / sys.argv[4], arcname="report.json")
        for key, trial in report["trials"].items():
            for index, row in enumerate(trial["rounds"], 2):
                directory = pathlib.Path(key) / f"projection-{index}-{row['arm']}"
                for name in ("http-result.json", "http-workload.json", "turns.jsonl"):
                    archive.add(out / report["directory"] / directory / name, arcname=str(directory / name))
os.replace(file.name, out / sys.argv[3])
"""


def read(path):
    return json.loads(path.read_bytes())


def verify_rounds(root, name, trial, arms, ids):
    a, b = arms
    assert trial["phase"] == "complete" and [row["arm"] for row in trial["rounds"]] == [a, b, b, a]
    return [verify_burst(root, root / name / f"projection-{i}-{row['arm']}", row, ids)
            for i, row in enumerate(trial["rounds"], 2)]


def collect(directory=HERE, report_name="c4-joint-shortlist.json"):
    path = directory / report_name
    if not path.exists() or read(path)["phase"] != "complete":
        return
    verified = directory / "http-verification.json"
    digest = sha(path)
    if verified.exists() and read(verified)["report_sha256"] == digest:
        return
    job = read(directory / "job.json")
    with tempfile.TemporaryDirectory(dir=directory) as name:
        stage = Path(name)
        remote = job["output"]
        subprocess.run(["instabox", "exec", "--timeout", "45", "rtx6000", "--", "python3", "-c", GUEST,
                        remote, job["package_sha256"], ARCHIVE, report_name], check=True, timeout=65)
        subprocess.run(["instabox", "pull", "rtx6000", remote + "/" + ARCHIVE, str(stage / ARCHIVE)], check=True, timeout=75)
        with tarfile.open(stage / ARCHIVE) as archive:
            names = archive.getnames()
            assert len(names) == len(set(names)) == 37
            assert all(member.isfile() for member in archive)
            archive.extractall(stage, filter="data")
        report = read(stage / "report.json")
        # The wake collector pretty-prints its local copy. Compare the decoded values.
        assert report == read(path) and report["package_sha256"] == job["package_sha256"]
        reference = read(directory.parent / "kv-c4-k8v5/kv-serving.json")["arms"]["q8"]
        ids = reference["rounds"][0]["generated_ids"]
        expected = reference["heads"]
        assert len(expected) == 28
        raw, gains = {}, {}
        for arms in report["timed_pairs"]:
            key = "-to-".join(arms)
            rows = verify_rounds(stage, key, report["trials"][key], arms, ids)
            gains[key] = [100 * (rows[m]["continuation_aggregate_tok_s"] / rows[n]["continuation_aggregate_tok_s"] - 1)
                          for n, m in ((0, 1), (3, 2))]
            raw[key] = rows
        assert len(raw) == 3
        quality = {}
        for arm, q in report["quality"].items():
            recorded_heads = [q["heads"]] if "heads" in q else [
                report["trials"]["-to-".join(pair)]["heads"] for pair in report["timed_pairs"] if pair[1] == arm
            ]
            assert all(heads.keys() == expected.keys() for heads in recorded_heads)
            exact_sets = [{k for k, h in heads.items() if h["sha256"] == expected[k]["sha256"]} for heads in recorded_heads]
            assert not exact_sets or all(s == exact_sets[0] for s in exact_sets)
            uncertain = {k for k, h in expected.items() if h["control_top_probability"] <= 0.9}
            assert len(uncertain) == q["uncertain"]
            if exact_sets:
                assert (len(exact_sets[0]), len(exact_sets[0] & uncertain)) == (q["exact_heads"], q["exact_uncertain"])
            else:
                assert arm == report["timed_pairs"][0][0] and q["exact_heads"] == len(expected) and q["exact_uncertain"] == len(uncertain)
            rows = [r for pair in raw.values() for r in pair if r["arm"] == arm]
            assert len(rows) == 4
            paths = all(r["matched_tokens"] for r in rows)
            natural = q["answer_grades"]["cases"] == reference["answer_grades"]["cases"]
            passed = q["exact_heads"] == 28 and paths and natural
            assert paths == q["exact_http_paths"] and passed == q["measured_quality_preserved"]
            quality[arm] = dict(exact_heads=q["exact_heads"], exact_uncertain=q["exact_uncertain"], natural_paths_match=natural,
                                timed_paths_match=paths, measured_quality_preserved=passed)
            if "heads" not in q:
                quality[arm]["archived_head_vectors_with_digests"] = len(recorded_heads) * len(expected)
        result = dict(report_sha256=digest, archive_sha256=sha(stage / ARCHIVE), package_sha256=job["package_sha256"],
                      raw_http=raw, paired_late_gain_percent=gains, quality=quality)
        (stage / "receipt").write_text(json.dumps(result, indent=2) + "\n")
        os.replace(stage / ARCHIVE, directory / ARCHIVE)
        os.replace(stage / "receipt", verified)
