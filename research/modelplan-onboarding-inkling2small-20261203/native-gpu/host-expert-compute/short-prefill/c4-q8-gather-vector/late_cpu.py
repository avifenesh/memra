"""Observe native CPU consumption over the same 30 four-slot grants used for decode timing."""

import os
from pathlib import Path
import time
from types import SimpleNamespace


def task_counters(directory):
    stat = (directory / "stat").read_text().rsplit(")", 1)[1].split()
    values = dict(
        start_ticks=int(stat[19]),
        user_ticks=int(stat[11]),
        system_ticks=int(stat[12]),
        minor_faults=int(stat[7]),
        major_faults=int(stat[9]),
    )
    for line in (directory / "status").read_text().splitlines():
        key, sep, value = line.partition(":")
        if sep and key in ("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches"):
            values[key] = int(value)
    schedstat = directory / "schedstat"
    if schedstat.is_file():
        values["run_ns"], values["runnable_wait_ns"], values["timeslices"] = map(
            int, schedstat.read_text().split()[:3]
        )
    return values


def snapshot(pid, workers):
    start = time.monotonic_ns()
    root = Path("/proc") / str(pid)
    tasks = {"process": task_counters(root)}
    tasks.update({str(t): task_counters(root / "task" / str(t)) for t in workers})
    ticks = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    end = time.monotonic_ns()
    return dict(
        midpoint_ns=(start + end) // 2,
        observation_ns=end - start,
        tasks=tasks,
        guest_ticks=ticks,
    )


class LateCPU:
    def __init__(self, pid, workers, users, prefix, output):
        self.pid, self.workers, self.users = pid, list(workers), users
        self.prefix, self.output = prefix, output
        self.lengths = {}
        self.before = self.after = None
        self.grants = self.intervening_grants = 0

    def scheduler(self, sched):
        observation = self

        class Native(sched.PrefillNative):
            def step_prompts(self, spans):
                result = super().step_prompts(spans)
                for slot, pos, tokens, emit in spans:
                    if emit:
                        observation.lengths[slot] = pos + len(tokens)
                return result

            def joint_step(self, rows):
                late = len(rows) == observation.users and all(
                    pos - observation.lengths[s] >= observation.prefix - 1
                    for s, _, pos, _ in rows
                )
                if late and observation.before is None:
                    # The serving process creates its gather pool on the first upload.
                    # Enumerate the live team at the start of the measured interval.
                    from placement_trial import snapshot as worker_masks
                    observation.workers = list(worker_masks(observation.pid))
                    observation.before = snapshot(observation.pid, observation.workers)
                if (
                    not late
                    and observation.before is not None
                    and observation.after is None
                ):
                    observation.intervening_grants += 1
                result = super().joint_step(rows)
                if late:
                    observation.grants += 1
                    if observation.grants == observation.output - observation.prefix:
                        observation.after = snapshot(
                            observation.pid, observation.workers
                        )
                return result

        return SimpleNamespace(PrefillNative=Native, reset=sched.reset)

    def result(self, timed_grants):
        assert self.grants == timed_grants
        common = dict(
            full_width_grants=self.grants,
            intervening_grants=self.intervening_grants,
            complete=self.before is not None and self.after is not None,
        )
        if not common["complete"]:
            return common
        a, b = self.before, self.after
        elapsed = b["midpoint_ns"] - a["midpoint_ns"]
        ticks_per_sec = os.sysconf("SC_CLK_TCK")
        deltas = {}
        for task, start in a["tasks"].items():
            end = b["tasks"][task]
            assert end["start_ticks"] == start["start_ticks"]
            delta = {k: end[k] - v for k, v in start.items() if k != "start_ticks"}
            assert min(delta.values()) >= 0
            deltas[task] = delta

        def cores(task):
            return (
                (task["user_ticks"] + task["system_ticks"])
                / ticks_per_sec
                / (elapsed / 1e9)
            )

        guest = [x - y for x, y in zip(b["guest_ticks"], a["guest_ticks"], strict=True)]
        return dict(
            **common,
            wall_ns=elapsed,
            ticks_per_second=ticks_per_sec,
            observation_ns=a["observation_ns"] + b["observation_ns"],
            process_cores=cores(deltas["process"]),
            gather_worker_count=len(self.workers),
            gather_worker_cores=(
                sum(cores(deltas[str(t)]) for t in self.workers) if self.workers else None
            ),
            task_deltas=deltas,
            guest_ticks=guest,
            guest_steal_fraction=guest[7] / sum(guest)
            if len(guest) > 7 and sum(guest) > 0
            else None,
        )
