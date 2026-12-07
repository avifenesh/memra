"""Select four-row methods from the checkpoint's measured RTX projection shapes."""

import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kv-c4-k8v5"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan():
    live = read(BASE / "serving-live.json")
    parent = read(BASE / "job.json")
    assert parent["package_sha256"] == live["package_sha256"]
    expected = {arm: [r["http_result_sha256"] for r in rows] for arm, rows in live["rounds"].items()}
    script = """
import hashlib, json, pathlib, sys
base = pathlib.Path(sys.argv[1])
expected = json.loads(sys.argv[2])
rows = []
for arm, checks in expected.items():
    for index, check in enumerate(checks):
        found = [p for p in base.glob(f'{arm}-*/timed-{index}/http-result.json')
                 if hashlib.sha256(p.read_bytes()).hexdigest() == check]
        assert len(found) == 1
        burst = json.loads(found[0].read_bytes())
        counters = burst['decode_counters']
        assert burst['physical_slots'] == burst['client_peak_inflight'] == 4
        rows.append(dict(format=arm, index=index, http_sha256=check,
                         specialized_projections=counters['small_bf16_projections'],
                         grouped_launches=counters['grouped_bf16_launches']))
print(json.dumps(rows))
"""
    runs = json.loads(
        subprocess.check_output(
            [
                "instabox",
                "exec",
                "--timeout",
                "20",
                "rtx6000",
                "--",
                "/opt/venv/bin/python",
                "-c",
                script,
                parent["output"],
                json.dumps(expected),
            ],
            text=True,
            timeout=40,
        )
    )
    assert len(runs) == 4 and all(r["specialized_projections"] == r["grouped_launches"] == 0 for r in runs)
    wide_path = HERE.parent / "small-row/native/selection.json"
    narrow_path = HERE.parent / "narrow-columns/native-grouped/group-shared-report.json"
    selected_path = HERE.parent / "narrow-columns/native-grouped/serving/selection.json"
    wide, narrow, selected = map(read, (wide_path, narrow_path, selected_path))
    assert wide["checkpoint"] == narrow["checkpoint"] == selected["checkpoint"] == live["checkpoint"]
    assert selected["native_operator_package"] == narrow["package_sha256"]
    wide_rules = [r for r in wide["control_rules"] if r["rows"] == 4]
    narrow_rules = [r for r in selected["rules"] if r["rows"] == 4]
    assert len(wide_rules) == 2 and len(narrow_rules) == 3
    speeds = [
        {
            "inputs": d["inputs"],
            "outputs": d["outputs"],
            "speedup": 1 / d["median_paired_time_ratio"]["shared_weights"],
        }
        for d in wide["decisions"]
        if d["rows"] == 4
    ]
    cases = {c["cache"]: c["paired_speedup_vs_controls_by_half"] for c in narrow["cases"] if c["rows"] == 4}
    assert len(speeds) == 2 and cases.keys() == {"warm", "evicted"}
    return dict(
        checkpoint=live["checkpoint"],
        parent_package_sha256=parent["package_sha256"],
        measured_baseline=runs,
        rules=wide_rules + narrow_rules,
        wide_paired_speedups=speeds,
        narrow_paired_speedups_by_half=cases,
        narrow_operator_arms=narrow["arms"],
        source_sha256={p.name: digest(p) for p in (wide_path, narrow_path)},
        grouped_selection_sha256=digest(selected_path),
    )


if __name__ == "__main__":
    (HERE / "projection-plan.json").write_text(json.dumps(plan(), indent=2) + "\n")
