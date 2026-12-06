"""Read completed C4 timing bursts as soon as Layby writes them, including during answer grading."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

BASE = "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"
FIELDS = (
    "ttft_p50_s",
    "ttft_p95_s",
    "continuation_aggregate_tok_s",
    "continuation_median_tok_s_user",
    "end_to_end_aggregate_tok_s",
    "peak_clients",
    "full_width_continuation_steps",
    "median_native_step_ms",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def completed_burst(folder, cases, summary):
    row = read(folder / "http-result.json")
    sessions = read(folder / "http-workload.json")["sessions"]
    assert [s["id"] for s in sessions] == cases and set(row["users"]) == set(cases)
    assert (
        row["physical_slots"] == row["client_peak_inflight"] == len(cases)
        and row["output_tokens"] == 64
    )
    members = [dict(case=s["id"], tokens=s["turns"][0]["input_ids"]) for s in sessions]
    events = [
        json.loads(line)
        for line in (folder / "turns.jsonl").read_text().splitlines()
        if line
    ]
    sent = {e["session"]: e["sent"] for e in events if "session" in e}
    assert len(sent) == len(cases) and set(sent) == set(row["users"])
    for k, v in sent.items():
        row["users"][k]["sent_s"] = v
    measured = summary(row, members, output_tokens=64, prefix_tokens=34)
    return dict(
        metrics={k: measured[k] for k in FIELDS},
        http_result_sha256=digest(folder / "http-result.json"),
        workload_sha256=digest(folder / "http-workload.json"),
    )


def preload_progress(folder, checkpoint):
    ledger = folder / "runtime/range-ledger.json"
    if not ledger.is_file():
        return {}
    source = read(ledger)
    assert source["revision"] == checkpoint
    result = {}
    for phase in ("device", "host"):
        expected = {
            name: obj
            for name, obj in source["objects"].items()
            if obj[phase]["retained_bytes"]
        }
        progress = folder / f"{phase}-transfer.json"
        rows = read(progress) if progress.is_file() else {}
        assert set(rows) <= expected.keys()
        assert all(
            row["file"] == name
            and row["publisher_sha256"] == expected[name]["publisher_sha256"]
            and isinstance(row["wire_bytes"], int)
            and row["wire_bytes"] >= 0
            for name, row in rows.items()
        )
        result[phase] = dict(
            completed=len(rows),
            expected=len(expected),
            completed_wire_bytes=sum(row["wire_bytes"] for row in rows.values()),
        )
    return result


def guest(root):
    package = root / "engine" / ("memra-mel-kv-c4-k8v5-" + BASE[:16])
    results = root / "results" / package.name
    receipt = results / "kv-serving.json"
    assert digest(package / "files.json") == BASE
    if not receipt.is_file():
        return None
    source = read(receipt)
    assert source["package_sha256"] == BASE and source["concurrency"] == 4
    parent = root / "engine/memra-inkling-visit-profile-ad8465a8f13eead9"
    assert (
        digest(package / "visit_serving.py")
        == "c2124fd798c18d881118b5733997b825b04ac0856f017330946fdb7331ee7c35"
    )
    sys.path[:0] = [
        str(package),
        str(parent),
        str(root / "engine/mel-runtime-py313/deps"),
    ]
    from visit_serving import summarize

    prior = {
        mode: [dict(metrics={k: r[k] for k in FIELDS}) for r in arm["rounds"]]
        for mode, arm in source["arms"].items()
    }
    name = source.get("directory")
    mode = source.get("active")
    phase = source["phase"]
    preload = {}
    if name is not None and mode in ("q8", "k8v5"):
        assert Path(name).name == name and name.startswith(mode + "-")
        folder = results / name
        preload = preload_progress(folder, source["checkpoint"])
        rounds = []
        for ordinal in range(2):
            chunk = folder / f"timed-{ordinal}"
            if (chunk / "http-result.json").exists():
                rounds.append(completed_burst(chunk, source["cases"], summarize))
        if rounds:
            if mode in prior:
                assert [r["metrics"] for r in rounds] == [
                    r["metrics"] for r in prior[mode]
                ]
            prior[mode] = rounds
    return dict(
        package_sha256=BASE,
        checkpoint=source["checkpoint"],
        gpu=source["gpu"],
        concurrency=4,
        phase=phase,
        active=mode,
        completed_quality_arms=list(source["arms"]),
        preload=preload,
        rounds=prior,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guest", type=Path)
    args = parser.parse_args()
    if args.guest:
        print(json.dumps(guest(args.guest), separators=(",", ":")))
        return
    here = Path(__file__).resolve().parent
    out = here / "serving-live.json"
    if out.is_file() and read(out)["phase"] == "complete":
        return
    cli = Path.home() / ".local/bin/instabox"
    proc = subprocess.run(
        [
            str(cli),
            "exec",
            "--stdin",
            "--timeout",
            "25",
            "rtx6000",
            "--",
            "/opt/venv/bin/python",
            "-",
            "--guest",
            "/data/workspace/inkling-small",
        ],
        input=Path(__file__).read_bytes(),
        capture_output=True,
        timeout=45,
        check=True,
    )
    obs = json.loads(proc.stdout)
    if obs is not None and (not out.is_file() or read(out) != obs):
        pending = out.with_suffix(".pending")
        pending.write_text(json.dumps(obs, indent=2) + "\n")
        pending.replace(out)


if __name__ == "__main__":
    main()
