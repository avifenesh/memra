"""Count gather-worker hardware events while varying only the page size of resident host weights."""

import argparse
import ctypes as ct
import errno
import hashlib
import json
import mmap
import os
import platform
import re
import resource
import select
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median

from geometry import PAGE, PMD, coverage, interiors, merge, size

EVENTS = (
    "cpu-cycles",
    "instructions",
    "dtlb_load_misses.walk_completed_4k",
    "dtlb_load_misses.walk_completed_2m_4m",
    "mem_load_retired.l3_miss",
    "dtlb_load_misses.walk_active",
    "exe_activity.bound_on_stores",
)


class Span(ct.Structure):
    _fields_ = [("start", ct.c_void_p), ("length", ct.c_size_t)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def address(mapping):
    return ct.addressof(ct.c_char.from_buffer(mapping))


def touch(mapping, ranges):
    for lo, hi in ranges:
        for page in range(lo, hi, PAGE):
            _ = mapping[page]


def pmd_bytes(mapping):
    start = address(mapping)
    end = start + len(mapping)
    total = 0
    active = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        match = re.match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)
        if match:
            active = start <= int(match[1], 16) and int(match[2], 16) <= end
        elif active and line.startswith("ShmemPmdMapped:"):
            total += int(line.split()[1]) * 1024
    return total


def install(stack, root, source, name, ranges, promote, strategy):
    target = root / name
    fd = stack.enter_context(target.open("x+b", buffering=0))
    fd.truncate((source / name).stat().st_size)
    mapping = stack.enter_context(mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_WRITE))
    if address(mapping) % PMD:
        raise ValueError("tmpfs mapping was not PMD aligned")
    mapping.madvise(mmap.MADV_NOHUGEPAGE)
    allocated = coverage(ranges, PAGE)
    huge = interiors(allocated) if promote else []
    failures = {}

    def advise(operation):
        start = time.perf_counter_ns()
        for lo, hi in huge:
            mapping.madvise(mmap.MADV_HUGEPAGE, lo, hi - lo)
            try:
                mapping.madvise(operation, lo, hi - lo)
            except OSError as exc:
                if exc.errno not in (errno.ENOMEM, errno.EAGAIN, errno.EBUSY):
                    raise
                code = errno.errorcode[exc.errno]
                failures[code] = failures.get(code, 0) + 1
        return time.perf_counter_ns() - start

    preparation = (
        advise(23) if strategy == "populate" else 0
    )  # Linux MADV_POPULATE_WRITE
    begin = time.perf_counter_ns()
    with (source / name).open("rb") as src:
        for lo, hi in ranges:
            src.seek(lo)
            fd.seek(lo)
            remaining = hi - lo
            while remaining:
                data = src.read(min(4 << 20, remaining))
                if not data:
                    raise EOFError(name)
                if fd.write(data) != len(data):
                    raise OSError("short checkpoint write")
                remaining -= len(data)
    touch(mapping, allocated)
    staging = time.perf_counter_ns() - begin
    assert os.fstat(fd.fileno()).st_blocks * 512 == size(allocated)
    if strategy == "collapse":
        assert pmd_bytes(mapping) == 0
        preparation = advise(25)  # Linux MADV_COLLAPSE
    touch(mapping, allocated)
    observed = pmd_bytes(mapping)
    after = os.fstat(fd.fileno()).st_blocks * 512
    assert (
        after == size(allocated) and 0 <= observed <= size(huge) and observed % PMD == 0
    )
    return mapping, {
        "source_bytes": size(ranges),
        "allocated_bytes": after,
        "shmem_pmd_mapped": observed,
        "eligible_pmd_bytes": size(huge),
        "promotion_errors": failures,
        "advised_runs": len(huge),
        "preparation_ns": preparation,
        "staging_ns": staging,
    }


def ack(command, writer, reader):
    os.write(writer, (command + "\n").encode())
    if (
        not select.select([reader], [], [], 10)[0]
        or os.read(reader, 64).strip(b"\x00\n\r ") != b"ack"
    ):
        raise RuntimeError("perf did not acknowledge " + command)


@contextmanager
def counters(tids, temp, values):
    control_r, control_w = os.pipe()
    ack_r, ack_w = os.pipe()
    path = temp / "perf.csv"
    with ExitStack() as stack:
        for fd in (control_r, control_w, ack_r, ack_w):
            stack.callback(os.close, fd)
        args = [
            "perf",
            "stat",
            "--delay=-1",
            "--control",
            f"fd:{control_r},{ack_w}",
            "--no-big-num",
            "-x",
            ";",
            "-o",
            str(path),
            "-t",
            ",".join(map(str, tids)),
            "-e",
            ",".join(f"cpu_core/{e}/u" for e in EVENTS),
        ]
        proc = subprocess.Popen(
            args,
            pass_fds=(control_r, ack_w),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            ack("enable", control_w, ack_r)
            yield
            ack("disable", control_w, ack_r)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            _, err = proc.communicate(timeout=10)
            if proc.returncode not in (0, 130, -2):
                raise RuntimeError(err)
    coverage_pct = []
    for row in path.read_text().splitlines():
        parts = row.split(";")
        if len(parts) > 4 and parts[2].startswith("cpu_core/"):
            event = parts[2].split("/")[1]
            if parts[0].startswith("<"):
                raise RuntimeError("unavailable PMU counter " + event)
            values[event] = values.get(event, 0) + int(float(parts[0]))
            coverage_pct.append(float(parts[4]))
    assert set(values) == set(EVENTS) and min(coverage_pct) >= 90, (
        values,
        coverage_pct,
    )
    values["min_counter_running_pct"] = min(coverage_pct)


def profile(args, root):
    prompt, late = [json.loads(p.read_bytes()) for p in (args.prompt, args.decode)]
    assert (
        prompt["checkpoint"] == late["checkpoint"]
        and prompt["policy_sha256"] == late["policy_sha256"]
    )
    assert sha(args.library) == late["library_sha256"]
    waves = {
        "prompt": prompt["sample"],
        "late_decode": [w for file in late["by_file"].values() for w in file["sample"]],
    }
    ranges = {}
    for group in waves.values():
        for w in group:
            for name, lo, hi in w["ranges"]:
                ranges.setdefault(name, []).append((lo, hi))
    ranges = {name: merge(runs) for name, runs in ranges.items()}
    disk = {"model-00002.safetensors", "model-00026.safetensors"}
    lib = ct.CDLL(str(args.library))
    lib.make_team.argtypes = [ct.c_char_p]
    lib.make_team.restype = ct.c_void_p
    lib.drop_team.argtypes = [ct.c_void_p]
    lib.drop_team.restype = None
    lib.gather.argtypes = [
        ct.c_void_p,
        ct.POINTER(Span),
        ct.c_size_t,
        ct.c_void_p,
        ct.c_size_t,
    ]
    lib.gather.restype = ct.c_bool
    cpus = prompt["cpu_masks"]["4"]
    assert cpus == [0, 1, 2, 3] and set(range(5)) <= os.sched_getaffinity(0)
    model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    result = {
        "checkpoint": prompt["checkpoint"],
        "policy_sha256": prompt["policy_sha256"],
        "kernel": platform.release(),
        "cpu": model,
        "cpus": cpus,
        "organizer_cpu": 4,
        "library_sha256": sha(args.library),
        "prompt_sha256": sha(args.prompt),
        "decode_sha256": sha(args.decode),
        "method_sha256": sha(Path(__file__)),
        "fixture_allocation_order": args.first,
        "strategy": args.strategy,
        "backing": {},
        "cases": {},
    }
    with ExitStack() as stack:
        mappings = {"base": {}, "large": {}}
        shared_disk = {}
        for name in disk:
            src = stack.enter_context((args.source / name).open("rb"))
            shared_disk[name] = stack.enter_context(
                mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_COPY)
            )
            touch(shared_disk[name], coverage(ranges[name], PAGE))
        for arm in [args.first, "base" if args.first == "large" else "large"]:
            folder = root / arm
            folder.mkdir()
            entries = {}
            for name, runs in sorted(ranges.items()):
                if name in disk:
                    mappings[arm][name] = shared_disk[name]
                    continue
                mappings[arm][name], entries[name] = install(
                    stack,
                    folder,
                    args.source,
                    name,
                    runs,
                    arm == "large",
                    args.strategy,
                )
            result["backing"][arm] = entries
        assert (
            sum(row["shmem_pmd_mapped"] for row in result["backing"]["large"].values())
            > 0
        )
        limit = max(w["bytes"] for group in waves.values() for w in group)
        banks = [stack.enter_context(mmap.mmap(-1, limit)) for _ in range(2)]
        for bank in banks:
            bank[:] = bytes(limit)
        ptrs = [address(b) for b in banks]
        pool = lib.make_team(b"0,1,2,3")
        stack.callback(lib.drop_team, pool)
        tids = sorted(
            int(p.name)
            for p in Path("/proc/self/task").iterdir()
            if (p / "comm").read_text().strip().startswith("memra-wave-copy")
        )
        assert len(tids) == 4 and {tuple(os.sched_getaffinity(t)) for t in tids} == {
            (c,) for c in cpus
        }
        os.sched_setaffinity(0, {4})
        for case, group in waves.items():
            tables = {}
            for arm in mappings:
                tables[arm] = []
                for w in group:
                    spans = [
                        Span(address(mappings[arm][n]) + lo, hi - lo)
                        for n, lo, hi in w["ranges"]
                    ]
                    tables[arm].append(
                        ((Span * len(spans))(*spans), w["bytes"], w["sha256"])
                    )

            def sweep(arm, verify=False):
                for i, (spans, n, digest) in enumerate(tables[arm]):
                    assert lib.gather(pool, spans, len(spans), ptrs[i % 2], n)
                    if verify:
                        assert (
                            hashlib.sha256(memoryview(banks[i % 2])[:n]).hexdigest()
                            == digest
                        )

            for arm in tables:
                sweep(arm, True)
            pairs = []
            for order in (("base", "large"), ("large", "base")) * 3:
                row = {}
                for arm in order:
                    sweep(arm)
                    events = {}
                    with counters(tids, root, events):
                        before = resource.getrusage(resource.RUSAGE_SELF)
                        cpu = time.process_time_ns()
                        start = time.perf_counter_ns()
                        for _ in range(args.repeat):
                            sweep(arm)
                        wall = time.perf_counter_ns() - start
                        used = time.process_time_ns() - cpu
                        after = resource.getrusage(resource.RUSAGE_SELF)
                    row[arm] = {
                        "wall_ns": wall,
                        "cpu_ns": used,
                        "minor_faults": after.ru_minflt - before.ru_minflt,
                        "major_faults": after.ru_majflt - before.ru_majflt,
                        "events": events,
                    }
                pairs.append(row)
            for arm in tables:
                sweep(arm, True)
            work = sum(w["bytes"] for w in group) * args.repeat
            result["cases"][case] = {
                "wave_count": len(group),
                "bytes_per_arm_per_pair": work,
                "sweeps_per_arm": args.repeat,
                "paired": pairs,
                "median_paired_speedup": median(
                    r["base"]["wall_ns"] / r["large"]["wall_ns"] for r in pairs
                ),
                "median_base_GB_s": median(work / r["base"]["wall_ns"] for r in pairs),
                "median_large_GB_s": median(
                    work / r["large"]["wall_ns"] for r in pairs
                ),
                "median_4k_walk_reduction": median(
                    1 - r["large"]["events"][EVENTS[2]] / r["base"]["events"][EVENTS[2]]
                    for r in pairs
                ),
                "speed_wins": sum(
                    r["large"]["wall_ns"] < r["base"]["wall_ns"] for r in pairs
                ),
            }
            print(
                case,
                result["cases"][case]["median_paired_speedup"],
                file=sys.stderr,
                flush=True,
            )
        for arm, entries in result["backing"].items():
            for name, row in entries.items():
                row["final_pmd_mapped"] = pmd_bytes(mappings[arm][name])
                assert (
                    row["shmem_pmd_mapped"]
                    <= row["final_pmd_mapped"]
                    <= row["eligible_pmd_bytes"]
                )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prompt", "decode", "library"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", choices=("base", "large"), required=True)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--strategy", choices=("populate", "collapse"), required=True)
    args = ap.parse_args()
    assert args.repeat > 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(
            [
                "mount",
                "-t",
                "tmpfs",
                "-o",
                "size=3G,huge=advise",
                "memra-gather-pages",
                tmp,
            ],
            check=True,
        )
        try:
            result = profile(args, root)
        finally:
            subprocess.run(["umount", tmp], check=True)
    print(json.dumps(result, indent=2))
