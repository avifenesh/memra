"""Measure GPU activity and driver time on matched late four-user decode grants."""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import os
import subprocess

import c4_trace_timing as timing
from c4_device_activity import analyze
from c4_driver_profile import mark
from copy_loop import cold_start


POSITIONS = (34, 35, 36)


def prepare(here, dest):
    source = here / "host_trace.cpp"
    library = dest / "c4-deferred-trace.so"
    subprocess.run([
        "g++", "-std=c++17", "-O2", "-shared", "-fPIC", source,
        "-I/usr/local/cuda/include", "-L/usr/local/cuda/lib64",
        "-Wl,-rpath,/usr/local/cuda/lib64", "-lcupti", "-o", library,
    ], check=True, capture_output=True, timeout=90)

    def injection(directory):
        marker = directory / "window"
        marker.write_bytes(bytes(4))
        return dict(CUDA_INJECTION64_PATH=str(library), MEMRA_CUPTI_WINDOW=str(marker),
                    MEMRA_CUPTI_TRACE=str(directory / "activity.tsv"),
                    MEMRA_CUPTI_HOST_TRACE=str(directory / "host.tsv"))

    probe = timing.deferred_probe(SimpleNamespace(injection=injection), here, dest)
    if not probe["verified"]:
        return probe, {}
    gate = dest / "trace-start"
    os.mkfifo(gate, 0o600)
    return probe, dict(injection(dest), MEMRA_CUPTI_DEFER=str(gate))


@contextmanager
def loaded(load, environment):
    # Only the model startup inherits the injection variables. Other probes use
    # their own output directories and run independently of this process.
    with ExitStack() as stack:
        with patch.dict(os.environ, environment):
            proc = stack.enter_context(load)
        yield proc


def capture(proc, dest, sched, clients, members, ids, recorded, activate=timing.activate, marker=mark,
            *, arms=("immediate", "deferred"), positions=POSITIONS):
    assert positions and tuple(sorted(set(positions))) == tuple(positions) and positions[0] >= 1
    assert len(arms) == len(set(arms)) and 1 <= len(arms) * len(positions) <= 8
    by_length = {len(m["tokens"]): m for m in members}
    assert len(by_length) == len(members) == 4 and len(recorded) >= positions[-1]
    opening = recorded[0]["positions"]
    users = {slot: by_length[length] for slot, length in opening}
    assert set(users) == set(range(4)) and {m["case"] for m in users.values()} == set(ids)
    windows = []
    for arm in arms:
        client = clients[arm]
        for slot in range(4):
            sched.reset(client, slot)
        cold_start(sched, proc, members[0]["tokens"][0])
        first = sched.prefill(client, [[s, 0, users[s]["tokens"], True] for s, _ in opening])
        assert first["tokens"] == [ids[users[s]["case"]][0] for s, _ in opening]
        for position in range(1, positions[-1] + 1):
            grant = recorded[position - 1]["positions"]
            assert len(grant) == 4 and {s for s, _ in grant} == set(users)
            assert all(at == len(users[s]["tokens"]) + position - 1 for s, at in grant)
            previous = [[s, ids[users[s]["case"]][position - 1]] for s, _ in grant]

            def decode():
                return sched.event(client, decode_sessions=previous, segmented_uploads=False)

            if position in positions:
                if not windows:
                    activate(proc, dest)
                number = len(windows) + 1
                event, interval = marker(proc, dest / "window", number, decode)
                counts = event["counters"]
                assert counts["ranked_visit_layers"] == counts["router_host_round_trips"] == 48
                windows.append(dict(interval, marker=number, arm=arm, position=position,
                                    starting_positions=event["starting_positions"], input=previous,
                                    output=event["tokens"], counters=counts))
            else:
                event = decode()
            assert event["event"] == "decoded_sessions" and event["batch"] == previous
            assert event["starting_positions"] == [at for _, at in grant]
            assert event["tokens"] == [ids[users[s]["case"]][position] for s, _ in grant]
        state = sched.event(client, memory_state=True)
        assert state["event"] == "memory_state" and 0 <= state["borrowed_decode_bytes"] <= state["decode_cache_bytes"]
        windows[-1]["native_memory_after_grant"] = state
    return windows


def activity_report(dest, windows):
    result = analyze(dest, windows)
    driver = {w["marker"]: [] for w in windows}
    with (dest / "host.tsv").open() as handle:
        footer = False
        for line in handle:
            assert not footer
            if line == "# end\n":
                footer = True
                continue
            marker, role, api, calls, wall, cpu, crossed = line.rstrip().split("\t")
            assert role in ("main", "other") and int(calls) > 0 and int(crossed) == 0
            driver[int(marker)].append(dict(thread=role, api=api, calls=int(calls),
                                            wall_ns=int(wall), cpu_ns=int(cpu)))
        assert footer
    for step in result["steps"]:
        apis = driver[step["marker"]]
        assert any(row["thread"] == "main" for row in apis)
        step["driver_apis"] = sorted(apis, key=lambda row: -row["wall_ns"])
        step["h2d_outside_kernels_ms"] = step["h2d_ms"] - step["overlap_ms"]
    return result


def report(dest, windows):
    result = activity_report(dest, windows)
    left, right = result["steps"][:len(POSITIONS)], result["steps"][len(POSITIONS):]
    assert len(left) == len(right) == len(POSITIONS)
    result["pairs"] = []
    for base, changed in zip(left, right, strict=True):
        assert (base["arm"], changed["arm"]) == ("immediate", "deferred")
        assert all(base[key] == changed[key] for key in ("position", "input", "output", "starting_positions"))
        assert base["counters"].get("deferred_retained_bytes", 0) == 0
        assert changed["counters"]["deferred_retained_bytes"] > 0
        result["pairs"].append(dict(position=base["position"],
            matched_expert_bytes=base["counters"]["expert_upload_bytes"] == changed["counters"]["expert_upload_bytes"],
            matched_gather_bytes=base["counters"].get("gathered_upload_bytes", 0) == changed["counters"].get("gathered_upload_bytes", 0),
            deferred_bytes=changed["counters"]["deferred_retained_bytes"],
            overlap_change_ms=changed["overlap_ms"] - base["overlap_ms"],
            h2d_outside_kernels_change_ms=changed["h2d_outside_kernels_ms"] - base["h2d_outside_kernels_ms"],
            idle_change_ms=changed["idle_ms"] - base["idle_ms"]))
    return result
