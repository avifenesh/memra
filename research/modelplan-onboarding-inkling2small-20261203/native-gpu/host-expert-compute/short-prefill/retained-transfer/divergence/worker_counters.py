"""Measure Linux PMU and scheduler counters for the already-pinned expert and gather teams."""

from contextlib import ExitStack
import csv
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

from study import digest, read, save


EVENTS = ("cycles", "instructions", "cache-references", "cache-misses")


def selected_layers(directory, cohort):
    path = directory / "all-registered-summary.json"
    evidence = read(path)
    baseline = directory / (cohort + "-all-registered.json")
    assert evidence["cohorts"][cohort]["timing_sha256"] == digest(baseline.read_bytes())
    ranked = [r["layer"] for r in evidence["priority_layers"] if r["grant"] == cohort]
    assert sorted(ranked) == list(range(48))
    chosen = []
    for lo, hi in ((0, 40), (40, 48)):
        group = [layer for layer in ranked if lo <= layer < hi]
        chosen.extend([*group[:2], group[len(group) // 2]])
    return sorted(chosen), digest(path.read_bytes())


def schedstat(tids):
    return {
        tid: list(map(int, Path(f"/proc/self/task/{tid}/schedstat").read_text().split()))
        for tid in tids
    }


class Counters:
    def __init__(self, resources, directory, team, pmu, tids):
        self.tids = tids
        self.report = directory / (team + ".csv")
        self.report.touch()
        # cat echoes only after perf has started counting the target TIDs. Closing its
        # input ends the recording while leaving the benchmark and worker pool alive.
        self.process = resources.enter_context(subprocess.Popen([
            "sudo", "-n", "/usr/bin/perf", "stat", "--per-thread", "-x", ",", "-o", str(self.report),
            "-e", ",".join(f"{pmu}/{event}/u" for event in EVENTS),
            "-t", ",".join(str(tid) for tid in tids), "--", "/bin/cat",
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
        resources.callback(self.process.stdin.close)
        self.process.stdin.write(b"ready\n")
        self.process.stdin.flush()
        ready, _, _ = select.select([self.process.stdout], [], [], 5)
        if not ready or self.process.stdout.readline() != b"ready\n":
            raise RuntimeError(f"perf failed to attach to {self.tids}")

    def finish(self):
        self.process.stdin.close()
        self.process.wait(timeout=5)
        if self.process.returncode:
            raise RuntimeError(f"perf exited with {self.process.returncode}")
        totals = {tid: {} for tid in self.tids}
        for row in csv.reader(self.report.read_text().splitlines()):
            if len(row) < 6 or not row[0].rsplit("-", 1)[-1].isdigit():
                continue
            tid = int(row[0].rsplit("-", 1)[1])
            name = row[3].split("/")[1]
            totals[tid][name] = {"count": int(row[1]), "running_pct": float(row[5])}
        assert all(set(row) == set(EVENTS) for row in totals.values())
        return totals


def profile(teams, run_once, repeats=8):
    """The existing paired timing run provides wall speed. Here we isolate worker counters."""
    all_tids = [tid for _, tids in teams.values() for tid in tids]
    with tempfile.TemporaryDirectory() as name, ExitStack() as resources:
        counters = {
            team: Counters(resources, Path(name), team, pmu, tids)
            for team, (pmu, tids) in teams.items()
        }
        before = schedstat(all_tids)
        start = time.perf_counter_ns()
        for _ in range(repeats):
            run_once()
        elapsed = time.perf_counter_ns() - start
        after = schedstat(all_tids)
        for counter in counters.values():
            counter.process.stdin.close()
        result = {}
        for team, counter in counters.items():
            rows = counter.finish()
            for tid, row in rows.items():
                row["cpu"] = sorted(os.sched_getaffinity(tid))
                row["running_ns"], row["runnable_ns"], row["timeslices"] = [
                    end - begin for begin, end in zip(before[tid], after[tid], strict=True)
                ]
            result[team] = rows
    return {"repeats": repeats, "elapsed_ns": elapsed, "teams": result}


def summarize(directory):
    rows = []
    files = {}
    for cohort in ("c8_grant_0", "c8_grant_1"):
        path = directory / (cohort + "-worker-counters.json")
        sample = read(path)
        files[cohort] = digest(path.read_bytes())
        baseline = read(directory / (cohort + "-all-registered.json"))
        chosen, selection_sha = selected_layers(directory, cohort)
        assert sample["selection_summary_sha256"] == selection_sha
        assert sample["map_sha256"] == baseline["map_sha256"]
        assert sorted(map(int, sample["results"])) == chosen
        for layer in chosen:
            for arm in ("control", "64"):
                layer_result = sample["results"][str(layer)][arm]
                reference = baseline["results"][str(layer)][arm]
                for key in ("verified_wave_sha256", "weight_bytes", "staged_bytes", "host_pairs"):
                    assert reference[key] == layer_result[key]
                measured = layer_result["worker_counters"]
                repeats = measured["repeats"]
                row = {"cohort": cohort, "layer": layer, "arm": arm, "repeats": repeats,
                       "steady_host_ms": layer_result["host_wall_ms"],
                       "profiled_host_ms": measured["elapsed_ns"] / 1e6 / repeats,
                       "host_pairs": layer_result["host_pairs"], "staged_bytes": layer_result["staged_bytes"]}
                for team, width in (("experts", 8), ("gather", 4)):
                    workers = list(measured["teams"][team].values())
                    assert len(workers) == width and all(len(w["cpu"]) == 1 for w in workers)
                    assert len({w["cpu"][0] for w in workers}) == width
                    sums = {e: sum(w[e]["count"] for w in workers) for e in EVENTS}
                    elapsed_ns = measured["elapsed_ns"]
                    run = sum(w["running_ns"] for w in workers)
                    wait = sum(w["runnable_ns"] for w in workers)
                    row[team] = {
                        **sums, "ipc": sums["instructions"] / sums["cycles"],
                        "cache_misses_per_kinst": 1000 * sums["cache-misses"] / sums["instructions"],
                        "core_utilization": run / (elapsed_ns * width),
                        "runnable_wait_ms_per_rep": wait / (1e6 * repeats),
                        "max_worker_running_over_mean": max(w["running_ns"] for w in workers) * width / run,
                        "minimum_counter_running_pct": min(w[e]["running_pct"] for w in workers for e in EVENTS),
                    }
                rows.append(row)
    save(directory / "registered-worker-summary.json", {
        "profile_sha256": files, "selection_summary_sha256": selection_sha, "rows": rows,
        "scope": "Targeted CPU-only sample on the Linux profiling rig. Eight repeats per arm. "
                 "Hardware events and scheduler accounting cover the pinned worker threads. "
                 "IPC and cache metrics can be compared within each worker team on this processor.",
    })


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
