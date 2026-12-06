"""Compare the two shipped copy schedules on identical C4 checkpoint maps and four pinned workers."""

import argparse
import ctypes as ct
import hashlib
import json
import mmap
import os
import resource
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from profile import Span, address, counters, install, sha, touch
from statistics import median

from geometry import PAGE, coverage, merge


def run(args, root):
    prompt, decode = [json.loads(p.read_bytes()) for p in (args.prompt, args.decode)]
    build = json.loads(args.build.read_bytes())
    assert (
        sha(args.library) == build["binary_sha256"]
        and decode["checkpoint"] == prompt["checkpoint"]
    )
    assert build["wave_copy_source"] == prompt["source_sha256"]["wave_gather_copy.rs"]
    assert build["pool_source"] == prompt["source_sha256"]["wave_gather_pool.rs"]
    groups = {
        "prompt": prompt["sample"],
        "late_decode": [
            wave for file in decode["by_file"].values() for wave in file["sample"]
        ],
    }
    ranges = {}
    for waves in groups.values():
        for wave in waves:
            for name, lo, hi in wave["ranges"]:
                ranges.setdefault(name, []).append((lo, hi))
    lib = ct.CDLL(str(args.library))
    lib.make_team.argtypes = [ct.c_char_p]
    lib.make_team.restype = ct.c_void_p
    lib.drop_team.argtypes = [ct.c_void_p]
    lib.drop_team.restype = None
    funcs = {"baseline": lib.gather, "block256": lib.gather_block256}
    for fn in funcs.values():
        fn.argtypes = [
            ct.c_void_p,
            ct.POINTER(Span),
            ct.c_size_t,
            ct.c_void_p,
            ct.c_size_t,
        ]
        fn.restype = ct.c_bool
    result = {
        "checkpoint": prompt["checkpoint"],
        "policy_sha256": prompt["policy_sha256"],
        "prompt_sha256": sha(args.prompt),
        "decode_sha256": sha(args.decode),
        "build_sha256": sha(args.build),
        "method_sha256": sha(Path(__file__)),
        "pmu_method_sha256": sha(Path(__file__).with_name("profile.py")),
        "first_arm": args.first,
        "cpus": [0, 1, 2, 3],
        "fixture_bytes_verified": True,
        "backing": {},
        "cases": {},
    }
    with ExitStack() as stack:
        maps = {}
        for name, extents in ranges.items():
            clean = merge(extents)
            if name in ("model-00002.safetensors", "model-00026.safetensors"):
                file = stack.enter_context((args.source / name).open("rb"))
                maps[name] = stack.enter_context(
                    mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
                )
                touch(maps[name], coverage(clean, PAGE))
                result["backing"][name] = {"kind": "publisher file"}
            else:
                mapping, row = install(
                    stack, root, args.source, name, clean, False, "collapse"
                )
                maps[name] = mapping
                result["backing"][name] = {
                    "kind": "private tmpfs",
                    "allocated_bytes": row["allocated_bytes"],
                    "shmem_pmd_mapped": row["shmem_pmd_mapped"],
                }
        limits = max(w["bytes"] for waves in groups.values() for w in waves)
        banks = [stack.enter_context(mmap.mmap(-1, limits)) for _ in range(2)]
        for bank in banks:
            bank[:] = bytes(limits)
        ptrs = [address(bank) for bank in banks]
        pool = lib.make_team(b"0,1,2,3")
        stack.callback(lib.drop_team, pool)
        tids = [
            int(p.name)
            for p in Path("/proc/self/task").iterdir()
            if (p / "comm").read_text().strip().startswith("memra-wave-copy")
        ]
        assert len(tids) == 4 and {tuple(os.sched_getaffinity(t)) for t in tids} == {
            (0,),
            (1,),
            (2,),
            (3,),
        }
        os.sched_setaffinity(0, {4})
        for case, waves in groups.items():
            tables = []
            for w in waves:
                spans = [
                    Span(address(maps[n]) + lo, hi - lo) for n, lo, hi in w["ranges"]
                ]
                tables.append(((Span * len(spans))(*spans), w["bytes"], w["sha256"]))

            def sweep(tag, verify):
                for i, (spans, length, digest) in enumerate(tables):
                    bank = i % 2
                    if verify:
                        banks[bank][:length] = bytes([0xA5]) * length
                    assert funcs[tag](pool, spans, len(spans), ptrs[bank], length)
                    if verify:
                        assert (
                            hashlib.sha256(memoryview(banks[bank])[:length]).hexdigest()
                            == digest
                        )

            order = (args.first, "block256" if args.first == "baseline" else "baseline")
            rows = []
            for arm in order:
                sweep(arm, True)
            for orders in (order, order[::-1]) * 4:
                pair = {}
                for arm in orders:
                    sweep(arm, False)
                    ev = {}
                    with counters(tids, root, ev):
                        before = resource.getrusage(resource.RUSAGE_SELF)
                        start = time.perf_counter_ns()
                        cpu = time.process_time_ns()
                        for _ in range(7):
                            sweep(arm, False)
                        used = time.process_time_ns() - cpu
                        wall = time.perf_counter_ns() - start
                        after = resource.getrusage(resource.RUSAGE_SELF)
                    pair[arm] = {
                        "wall_ns": wall,
                        "cpu_ns": used,
                        "minor_faults": after.ru_minflt - before.ru_minflt,
                        "major_faults": after.ru_majflt - before.ru_majflt,
                        "events": ev,
                    }
                rows.append(pair)
            for arm in order:
                sweep(arm, True)
            ratios = [r["baseline"]["wall_ns"] / r["block256"]["wall_ns"] for r in rows]
            result["cases"][case] = {
                "bytes_per_arm_per_pair": 7 * sum(w["bytes"] for w in waves),
                "wave_count": len(waves),
                "pairs": rows,
                "median_speedup": median(ratios),
                "wins": sum(v > 1 for v in ratios),
                "median_instruction_reduction": median(
                    1
                    - r["block256"]["events"]["instructions"]
                    / r["baseline"]["events"]["instructions"]
                    for r in rows
                ),
            }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "prompt", "decode", "library", "build"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--first", choices=("baseline", "block256"), required=True)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["mount", "-t", "tmpfs", "-o", "size=2G,huge=advise", "memra-copy-c4", tmp],
            check=True,
        )
        try:
            result = run(args, Path(tmp))
        finally:
            subprocess.run(["umount", tmp], check=True)
    print(json.dumps(result, indent=2))
