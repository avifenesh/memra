"""Time retained-pack admission and copying on two native four-user route histories."""

from collections import Counter, OrderedDict, defaultdict
import ctypes as ct
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import resource
from statistics import median
import struct
import sys
from time import perf_counter_ns

import numpy as np


POLICIES = {"grouped": (0, 0), "8GiB_second_visit_lru": (8 << 30, 2), "16GiB_first_visit_lru": (16 << 30, 1)}
PARTS = {f"{w}.{s}" for w in ("w1", "w2", "w3") for s in ("trellis", "suh", "svh")}


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def paged(size):
    length = (size + 4095) & ~4095
    pages = mmap.mmap(-1, length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                      prot=mmap.PROT_READ | mmap.PROT_WRITE)
    return np.frombuffer(pages, dtype=np.uint8, count=size)


def sources(bench, keys, sizes, checkpoint):
    physical = bench / "q8-c4-physical-cpu/source"
    manifest = bench / "kv-precision/c4-q8-pinned-retained/fields.json"
    templates = defaultdict(dict)
    meta = read(manifest)
    assert meta["revision"] == checkpoint
    for name, info in meta["fields"].items():
        fields = name.split(".")
        key = int(fields[3]) * 384 + int(fields[6])
        with (physical / info["file"]).open("rb") as f:
            f.seek(info["offset"])
            data = f.read(info["bytes"])
        assert sha256(data).hexdigest() == info["sha256"]
        role = ".".join(fields[-2:])
        if role in PARTS:
            templates[key][role] = np.frombuffer(data, dtype=np.uint8)
    by_size = defaultdict(list)
    for key, fields in templates.items():
        assert set(fields) == PARTS and sum(map(len, fields.values())) == sizes[key]
        by_size[sizes[key]].append(key)
    base = bench / "kv-precision/extent-backing/full-materialization/base"
    index = read(base / "model.safetensors.index.json")["weight_map"]
    headers = {}
    for shard in sorted(set(index.values())):
        with (base / shard).open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            headers[shard] = json.loads(f.read(length))
    bank = {}
    for key in sorted(keys):
        choices = sorted(by_size[sizes[key]])
        selected = key if key in templates else choices[key % len(choices)]
        prefix = f"model.llm.layers.{key // 384}.mlp.experts.{key % 384}."
        shard, = {index[prefix + role] for role in PARTS}
        offsets = sorted((*headers[shard][prefix + role]["data_offsets"], role) for role in PARTS)
        groups = []
        for start, stop, role in offsets:
            assert stop - start == len(templates[selected][role])
            if groups and groups[-1][-1][1] == start:
                groups[-1].append((start, stop, role))
            else:
                groups.append([(start, stop, role)])
        assert len(groups) < 9
        ranges = []
        for group in groups:
            start = group[0][0]
            part = np.empty(group[-1][1] - start, dtype=np.uint8)
            for a, b, role in group:
                part[a - start:b - start] = templates[selected][role]
            ranges.append(part)
        assert sum(map(len, ranges)) == sizes[key]
        bank[key] = ranges
    return bank, dict(manifest_sha256=fingerprint(manifest), verified_source_experts=len(templates),
                      exact_source_ids_in_workload=len(keys & templates.keys()), distinct_ids=len(keys),
                      distinct_source_bytes=sum(sizes[k] for k in keys))


class Span(ct.Structure):
    _fields_ = [("start", ct.c_void_p), ("length", ct.c_size_t)]


class Workers:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path))
        self.lib.make_team.argtypes, self.lib.make_team.restype = [ct.c_char_p], ct.c_void_p
        self.lib.drop_team.argtypes = [ct.c_void_p]
        self.lib.drop_team.restype = None
        self.lib.gather.argtypes = [ct.c_void_p, ct.POINTER(Span), ct.c_size_t, ct.c_void_p, ct.c_size_t]
        self.lib.gather.restype = ct.c_bool
        self.pool = self.lib.make_team(b"0,1,2,3")

    def copy(self, ranges, dest):
        view = (Span * len(ranges))(*(Span(r.ctypes.data, len(r)) for r in ranges))
        assert self.lib.gather(self.pool, view, len(view), dest.ctypes.data, len(dest))

    def close(self):
        self.lib.drop_team(self.pool)


def run(case, policy, bank, sizes, workers, verify=False, scatter=None, arena=None):
    limit, admission = POLICIES[policy]
    owners, visits = OrderedDict(), Counter()
    used = 0
    scratch = paged(64 << 20)
    scratch.fill(0)
    grants = []
    for groups in case["grants"]:
        counters = Counter()
        before = resource.getrusage(resource.RUSAGE_SELF)
        start = perf_counter_ns()
        for group in groups:
            pending, outgoing, writes = [], {}, []
            for key in group:
                visits[key] += 1
                size = sizes[key]
                charge = (size + 4095) & ~4095
                if key in owners:
                    owners.move_to_end(key)
                    if arena is not None:
                        arena.touch(key, size)
                    outgoing[key] = owners[key]
                    counters["reused"] += size
                elif limit and visits[key] >= admission:
                    if arena is not None:
                        dropped, dest = arena.acquire(key, size)
                        if dropped is not None:
                            used -= (len(owners.pop(dropped)) + 4095) & ~4095
                        counters["arena_fills"] += 1
                    else:
                        reuse = None
                        while used + charge > limit:
                            _, old = owners.popitem(last=False)
                            used -= (len(old) + 4095) & ~4095
                            if reuse is None and len(old) == size:
                                reuse = old
                            del old
                        dest = reuse if reuse is not None else paged(size)
                        counters["recycled" if reuse is not None else "allocated"] += 1
                    if scatter is None:
                        workers.copy(bank[key], dest)
                        counters["worker_calls"] += 1
                    else:
                        writes.append((bank[key], dest))
                    counters["copied"] += size
                    owners[key] = outgoing[key] = dest
                    used += charge
                    assert used <= limit
                else:
                    pending.append(key)
            if pending:
                count = sum(sizes[k] for k in pending)
                ranges = [r for k in pending for r in bank[k]]
                if scatter is None:
                    workers.copy(ranges, scratch[:count])
                    counters["worker_calls"] += 1
                else:
                    writes.append((ranges, scratch[:count]))
                counters["copied"] += count
                pos = 0
                for key in pending:
                    outgoing[key] = scratch[pos:pos + sizes[key]]
                    pos += sizes[key]
            if writes:
                scatter.copy_many(writes)
                counters["worker_calls"] += 1
            if verify:
                assert set(outgoing) == set(group)
                for key in group:
                    pos = 0
                    for original in bank[key]:
                        assert np.array_equal(outgoing[key][pos:pos + len(original)], original)
                        pos += len(original)
            outgoing.clear()
        counters["wall_ns"] = perf_counter_ns() - start
        after = resource.getrusage(resource.RUSAGE_SELF)
        counters.update(minor_faults=after.ru_minflt - before.ru_minflt,
                        major_faults=after.ru_majflt - before.ru_majflt,
                        voluntary_switches=after.ru_nvcsw - before.ru_nvcsw,
                        process_cpu_ns=round(1e9 * (after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime)))
        grants.append(counters)
    late = sum(grants[33:], Counter())
    assert late["copied"] + late["reused"] == case["late_bytes"]
    expected = arena.expected_late if arena is not None else case["late_expected_reuse_bytes"].get(policy, 0)
    assert late["reused"] == expected
    return dict(policy=policy, full_grants=len(grants), late_grants=30,
                late_mean_ms=late["wall_ns"] / 30e6, late_median_ms=median(v["wall_ns"] for v in grants[33:]) / 1e6,
                late=dict(late), full=dict(sum(grants, Counter())), byte_exact_verification=verify)


def main(bench, route_path, case_name, out):
    inputs = read(route_path)
    case, sizes = inputs["cases"][case_name], inputs["sizes"]
    keys = {k for grant in case["grants"] for group in grant for k in group}
    assert sum(sizes[k] for k in keys) == case["distinct_bytes"]
    bank, proof = sources(bench, keys, sizes, inputs["checkpoint"])
    library = bench / "kv-precision/cpu-gather/target/release/libinkling_c4_gather_profile.so"
    assert {0, 1, 2, 3, 4} <= os.sched_getaffinity(0)
    workers = Workers(library)
    os.sched_setaffinity(0, {4})
    result = dict(checkpoint=inputs["checkpoint"], routes_sha256=fingerprint(route_path), case=case_name,
                  physical=proof, worker_library_sha256=fingerprint(library), workers=[0, 1, 2, 3], main_cpu=4,
                  validation=[], rounds=[], scope="Ordinary host memory on the development CPU. Every logical expert has "
                  "private physical source memory and its exact safetensors run lengths. The 95 verified physical experts "
                  "supply content for other same-size experts. Each cache admission packs an individual destination. "
                  "A GPU serving run must include DMA, page locking and stream-safe retirement.")
    options = tuple(POLICIES)
    try:
        for p in options:
            result["validation"].append(run(case, p, bank, sizes, workers, verify=True))
        for p in (*options, *reversed(options), *reversed(options), *options):
            result["rounds"].append(run(case, p, bank, sizes, workers))
            stage = out.with_suffix(".pending")
            stage.write_text(json.dumps(result, indent=2) + "\n")
            stage.replace(out)
    finally:
        workers.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
