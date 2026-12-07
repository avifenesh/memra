"""Join server token times to process, gather-worker and device samples for a completed C8 burst."""

import hashlib
import json
from pathlib import Path
from statistics import median
import sys


def observations(job):
    raw = (Path.home() / ".instabox/jobs" / job / "out").read_bytes()
    return [json.loads(line) for line in raw[:raw.rfind(b"\n")+1].splitlines()]


def inside(rows, begin, end, stamp, margin=0):
    for a, b in zip(rows, rows[1:]):
        if begin + margin <= stamp(a) <= stamp(b) <= end - margin:
            seconds = (b["mono_ns"] - a["mono_ns"]) / 1e9
            if 0.5 <= seconds <= 2:
                yield a, b, seconds


def measure(directory, samples, workers, hz, worker_hz, width=8):
    payload = (directory / "http-result.json").read_bytes()
    http = json.loads(payload)
    server = (directory / "server-turns.json").read_bytes()
    assert hashlib.sha256(server).hexdigest() == http["server_turns_sha256"]
    turns = json.loads(server)
    assert len(turns) == http["client_peak_inflight"] == width and http["output_tokens"] == 64
    assert {t["session"] for t in turns} == set(http["users"])
    arrivals = []
    for turn in turns:
        assert turn["output_token_ids"] == http["users"][turn["session"]]["ids"]
        stamps = turn["token_arrivals_s"]
        assert len(stamps) == 64 and sorted(stamps) == stamps
        arrivals.append([turn["arrival_unix"] + x for x in stamps])
    windows = {"until_first_user_token": (max(t["arrival_unix"] for t in turns), min(s[0] for s in arrivals)),
               f"late_c{width}_tokens_34_to_64": (max(s[33] for s in arrivals), min(s[63] for s in arrivals))}
    sections = {}
    for name, (begin, end) in windows.items():
        assert end > begin
        measured = list(inside(samples, begin, end, lambda v: v["epoch_ns"] / 1e9))
        covered = sum(dt for _, _, dt in measured)
        section = dict(duration_s=end-begin, measured_device_s=covered, device_intervals=len(measured))
        if measured:
            native_ticks = native_seconds = 0
            for a, b, dt in measured:
                if a["native"] and b["native"] and (a["pid"], a["native"]["start_ticks"]) == (b["pid"], b["native"]["start_ticks"]):
                    native_ticks += b["native"]["cpu_ticks"] - a["native"]["cpu_ticks"]
                    native_seconds += dt
            section["native_process_cores"] = native_ticks / hz / native_seconds if native_seconds else None
            section["native_coverage_s"] = native_seconds
            section["device"] = {}
            for field in measured[0][1]["gpu"]:
                available = [(b["gpu"][field], dt) for _, b, dt in measured if b["gpu"][field] is not None]
                section["device"][field] = (sum(v*dt for v, dt in available) / sum(dt for _,dt in available)
                                            if available else None)
        if workers and measured:
            offsets = [v["epoch_ns"]-v["mono_ns"] for a,b,_ in measured for v in (a,b)]
            offset = median(offsets)
            jitter = max(abs(o-offset) for o in offsets) / 1e9
            section["clock_offset_range_s"] = (max(offsets)-min(offsets)) / 1e9
            selected = inside(workers, begin, end, lambda v: (v["mono_ns"] + offset) / 1e9, jitter)
            cpu_ticks = worker_seconds = minor_faults = major_faults = 0
            read_bytes = 0 if all("process_read_bytes" in v for v in workers) else None
            for a,b,dt in selected:
                team = a["worker_stat"]
                if len(team) != 4 or team.keys() != b["worker_stat"].keys():
                    continue
                for tid, start in team.items():
                    finish = b["worker_stat"][tid]
                    assert finish[0] == start[0] and min(finish[i]-start[i] for i in (1, 2)) >= 0
                    cpu_ticks += sum(finish[1:3]) - sum(start[1:3])
                    minor_faults += finish[3] - start[3]
                    major_faults += finish[4] - start[4]
                if read_bytes is not None:
                    read_bytes += b["process_read_bytes"] - a["process_read_bytes"]
                worker_seconds += dt
            section["gather_worker_cores"] = cpu_ticks / worker_hz / worker_seconds if worker_seconds else None
            section["worker_coverage_s"] = worker_seconds
            if worker_seconds:
                section.update(gather_minor_faults=minor_faults, gather_major_faults=major_faults)
                if read_bytes is not None:
                    section["process_read_bytes"] = read_bytes
        sections[name] = section
    return dict(http_sha256=hashlib.sha256(payload).hexdigest(), server_sha256=http["server_turns_sha256"],
                windows=sections)


def focused(output, identity, *, c4=False):
    rows = observations(identity["sampler_job"])
    result = dict(package_sha256=identity["package_sha256"], job=identity["observed_job"],
                  sampler=identity["sampler_job"], bursts={}, ended=False, sample_count=0)
    if not rows:
        return result
    header = rows[0]
    assert header["job"] == result["job"] and header["package"] == result["package_sha256"]
    hz = header["ticks_per_s"]
    samples = [v for v in rows if v.get("kind") == "sample"]
    result.update(ended=rows[-1].get("kind") == "end", sample_count=len(samples),
                  scope="Intervals between server token arrivals. Device-wide SM/PCIe, native CPU, four gather workers and native read_bytes.")
    for path in output.glob("*/*/http-result.json" if c4 else "control-77-*/*/http-result.json"):
        load, tag = path.parent.parent.name, path.parent.name
        selected = [v for v in samples if v["load"] == load and v["stage"] == tag]
        workers = [v for v in selected if "worker_stat" in v]
        http = json.loads(path.read_bytes())
        if c4:
            width = len(http["users"])
            assert http["physical_slots"] == 4 and width in (1, 4)
        else:
            width = 1 if tag.startswith("c1-") else 8
        burst = measure(path.parent, selected, workers, hz, hz, width=width)
        groups = []
        for grant in http["grants"]:
            gaps = [u["second_token_gap_s"] for u in http["users"].values() if u["slot"] in grant["emitted_sessions"]]
            if gaps:
                groups.append(dict(clients=len(gaps), median_first_to_second_s=median(gaps)))
        assert sum(g["clients"] for g in groups) == http["client_peak_inflight"]
        burst["first_to_second_by_prompt_grant"] = groups
        result["bursts"][f"{load}/{tag}" if c4 else tag] = burst
    return result


def run(output, device_receipt, *worker_receipts):
    header, *samples = observations(device_receipt["sampler_job"])
    assert header["job"] == device_receipt["observed_job"] and header["package"] == device_receipt["package_sha256"]
    teams = {}
    for receipt in worker_receipts:
        rows = observations(receipt["sampler_job"])
        if not rows:
            continue
        meta = rows[0]["header"]
        assert header["job"] == meta["job"] == receipt["observed_job"]
        assert header["package"] == meta["package_sha256"] == receipt["package_sha256"]
        if "load" in receipt:
            assert meta["load"] == receipt["load"]
        if "pid" in receipt:
            assert meta["pid"] == receipt["pid"]
        assert meta["load"] not in teams
        teams[meta["load"]] = (rows[1:], meta["ticks_per_second"])
    result = {}
    for filename in sorted(output.glob("host-budget-long-[0-2]-*/*/http-result.json")):
        directory, load = filename.parent, filename.parent.parent.name
        cohort = [v for v in samples if v.get("kind") == "sample" and v["load"] == load and v["stage"] == directory.name]
        worker, hz = teams.get(load, ([], header["ticks_per_s"]))
        team = [v for v in worker if v.get("stage") == directory.name]
        result[f"{load}/{directory.name}"] = measure(directory, cohort, team, header["ticks_per_s"], hz)
    return dict(package_sha256=header["package"], job=header["job"], device_sampler=device_receipt["sampler_job"],
                worker_sampler=worker_receipts[0]["sampler_job"], worker_samplers=[r["sampler_job"] for r in worker_receipts], bursts=result,
                scope="Intervals wholly between server token boundaries. GPU samples are device-wide. CPU counts are mean cores. Time to the first user token covers the first prompt grant; the late window begins when all eight have token 34 and ends when any has token 64.")


if __name__ == "__main__":
    if sys.argv[1] in ("--save-focused", "--save-c4"):
        output = Path(sys.argv[2])
        pending = output / "serving-phases.pending"
        pending.write_text(json.dumps(focused(output, json.loads(sys.argv[3]), c4=sys.argv[1] == "--save-c4")))
        pending.replace(output / "serving-phases.json")
    else:
        print(json.dumps(run(Path(sys.argv[1]), *map(json.loads, sys.argv[2:]))))
