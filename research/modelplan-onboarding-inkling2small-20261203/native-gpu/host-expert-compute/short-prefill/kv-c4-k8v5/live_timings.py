"""Read completed C4 timing bursts as soon as Layby writes them, including during answer grading."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean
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
    lengths = {row["users"][m["case"]]["slot"]: len(m["tokens"]) for m in members}
    late = [s for grant, s in zip(row["decode_grants"], row["decode_steps"], strict=True)
            if len(grant) == 4 and all(pos - lengths[slot] >= 33 for slot, pos in grant)]
    assert len(late) == measured["full_width_continuation_steps"]
    totals = {key: sum(s["counts"][key] for s in late) for key in
              ("expert_upload_bytes", "expert_upload_calls", "kernel_launches", "router_host_round_trips")}
    gathered = [s["counts"]["gathered_upload_bytes"] for s in late if "gathered_upload_bytes" in s["counts"]]
    assert totals["expert_upload_bytes"] == measured["late_expert_upload_bytes"]
    assert len(late) > 0 and sum(gathered) <= totals["expert_upload_bytes"]
    if len(gathered) == len(late):
        totals.update(gathered_upload_bytes=sum(gathered),
                      outside_gathered_waves_bytes=totals["expert_upload_bytes"] - sum(gathered))
    return dict(
        metrics={k: measured[k] for k in FIELDS},
        http_result_sha256=digest(folder / "http-result.json"),
        workload_sha256=digest(folder / "http-workload.json"),
        native_prompt=[g["native_counters"] for g in row["grants"]],
        native_late=dict(steps=len(late), reported_gathered_steps=len(gathered), totals=totals),
    )

def quality_summary(heads):
    assert len(heads) == 28
    uncertain = [r for r in heads.values() if r["control_top_probability"] <= 0.90]
    return dict(heads=len(heads), exact_fp32=sum(r["fp32_exact"] for r in heads.values()),
                argmax_matches=sum(r["argmax_equal"] for r in heads.values()),
                mean_kl=mean(r["kl_reference_to_arm"] for r in heads.values()),
                non_saturated_heads=len(uncertain), non_saturated_argmax_matches=sum(r["argmax_equal"] for r in uncertain),
                non_saturated_kl=mean(r["kl_reference_to_arm"] for r in uncertain) if uncertain else None)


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

    prior = {}
    quality = {mode: quality_summary(arm["heads"]) for mode, arm in source["arms"].items()}
    for finished, arm in source["arms"].items():
        expected = [{k: r[k] for k in FIELDS} for r in arm["rounds"]]
        for folder in sorted(results.glob(f"{finished}-[0-9]*"), reverse=True):
            chunks = [folder / f"timed-{i}" for i in range(len(expected))]
            if any(not (chunk / "http-result.json").is_file() for chunk in chunks):
                continue
            measured = [completed_burst(chunk, source["cases"], summarize) for chunk in chunks]
            if [r["metrics"] for r in measured] == expected:
                prior[finished] = measured
                break
        assert finished in prior, f"completed {finished} arm has no matching HTTP receipts"
    name = source.get("directory")
    mode = source.get("active")
    phase = source["phase"]
    preload = {}
    if mode in ("q8", "k8v5") and mode not in quality and phase in ("serving", "grading"):
        quality[mode] = quality_summary(source["active_quality"]["heads"])
    if name is not None and mode in ("q8", "k8v5"):
        assert Path(name).name == name and name.startswith(mode + "-")
        folder = results / name
        preload = preload_progress(folder, source["checkpoint"])
        if mode not in prior:
            chunks = [folder / f"timed-{ordinal}" for ordinal in range(2)]
            rounds = [completed_burst(chunk, source["cases"], summarize) for chunk in chunks
                      if (chunk / "http-result.json").is_file()]
            if rounds:
                prior[mode] = rounds
    return dict(
        package_sha256=BASE,
        checkpoint=source["checkpoint"],
        gpu=source["gpu"],
        concurrency=4,
        phase=phase,
        active=mode,
        completed_quality_arms=list(source["arms"]),
        teacher_forced_against_q8=quality,
        preload=preload,
        rounds=prior,
    )


def refresh(here):
    out = here / "serving-live.json"
    existing = read(out) if out.is_file() else {}
    if existing.get("phase") == "complete" and "teacher_forced_against_q8" in existing:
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
    if obs is not None and existing != obs:
        pending = out.with_suffix(".pending")
        pending.write_text(json.dumps(obs, indent=2) + "\n")
        pending.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guest", type=Path)
    args = parser.parse_args()
    if args.guest:
        print(json.dumps(guest(args.guest), separators=(",", ":")))
        return
    here = Path(__file__).resolve().parent
    with (here / "live-timings.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        refresh(here)


if __name__ == "__main__":
    main()
