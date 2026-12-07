"""Compare one pool dispatch per separate destination with a single group dispatch."""

import ctypes as ct
import json
import os
from pathlib import Path
import sys

from bench_packs import POLICIES, Span, Workers, fingerprint, read, run, sources
from arena import HostArena


class Job(ct.Structure):
    _fields_ = [("dest", ct.c_void_p), ("len", ct.c_size_t), ("spans", ct.POINTER(Span)), ("count", ct.c_size_t)]


class Scatter:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path))
        self.lib.make_team.argtypes, self.lib.make_team.restype = [ct.c_char_p], ct.c_void_p
        self.lib.drop_team.argtypes, self.lib.drop_team.restype = [ct.c_void_p], None
        self.lib.scatter.argtypes = [ct.c_void_p, ct.POINTER(Job), ct.c_size_t]
        self.lib.scatter.restype = ct.c_bool
        self.pool = self.lib.make_team(b"0,1,2,3")

    def copy_many(self, writes):
        spans = [(Span * len(ranges))(*(Span(r.ctypes.data, len(r)) for r in ranges)) for ranges, _ in writes]
        jobs = (Job * len(writes))(*(Job(dest.ctypes.data, len(dest), group, len(group))
                                     for (_, dest), group in zip(writes, spans, strict=True)))
        assert self.lib.scatter(self.pool, jobs, len(jobs))

    def close(self):
        self.lib.drop_team(self.pool)


def measure(bench, route_file, library, case_name, policy, output):
    assert policy in POLICIES and policy != "grouped"
    inputs = read(route_file)
    case, sizes = inputs["cases"][case_name], inputs["sizes"]
    keys = {k for grant in case["grants"] for group in grant for k in group}
    bank, proof = sources(bench, keys, sizes, inputs["checkpoint"])
    old_library = bench / "kv-precision/cpu-gather/target/release/libinkling_c4_gather_profile.so"
    workers, scatter = Workers(old_library), Scatter(library)
    os.sched_setaffinity(0, {4})
    result = dict(case=case_name, policy=policy, checkpoint=inputs["checkpoint"], physical=proof,
                  routes_sha256=fingerprint(route_file), scalar_library_sha256=fingerprint(old_library),
                  scatter_library_sha256=fingerprint(library), driver_sha256=fingerprint(Path(__file__)),
                  harness_sha256=fingerprint(Path(__file__).with_name("bench_packs.py")), rounds=[])
    def sample(arm, verify=False):
        arena = HostArena(case, sizes, POLICIES[policy][0]) if arm.startswith("arena") else None
        row = run(case, "grouped" if arm == "grouped" else policy, bank, sizes, workers, verify=verify,
                  scatter=scatter if arm == "arena_scatter" else None, arena=arena)
        row["arm"] = arm
        if arena is not None:
            row["arena"] = dict(slots=arena.slots, bytes=arena.bytes, setup_ms=arena.setup_ms, expected_reuse_bytes=arena.expected_late)
        return row
    try:
        result["validation"] = [sample(arm, True) for arm in ("arena_individual", "arena_scatter")]
        arms = ("grouped", "dynamic", "arena_individual", "arena_scatter")
        for arm in (*arms, *reversed(arms), *reversed(arms), *arms):
            row = sample(arm)
            result["rounds"].append(row)
            tmp = output.with_suffix(".pending")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(output)
    finally:
        scatter.close()
        workers.close()


if __name__ == "__main__":
    measure(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5], Path(sys.argv[6]))
