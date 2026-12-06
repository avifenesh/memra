"""Time native host gathers at different worker counts on physically authenticated C4 prompt waves."""

import ctypes as ct
from contextlib import ExitStack
import hashlib
import json
import mmap
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np


HERE = Path(__file__).resolve().parent


class Span(ct.Structure):
    _fields_ = [("start", ct.c_void_p), ("length", ct.c_size_t)]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def measure(library, root, sampling, cpu_list):
    assert len(set(cpu_list)) == len(cpu_list) == 8 and set(cpu_list) <= os.sched_getaffinity(0)
    ranges = [row["ranges"] for row in sampling]
    lib = ct.CDLL(str(library))
    lib.make_team.argtypes = [ct.c_char_p]
    lib.make_team.restype = ct.c_void_p
    lib.drop_team.argtypes = [ct.c_void_p]
    lib.drop_team.restype = None
    lib.gather.argtypes = [ct.c_void_p, ct.POINTER(Span), ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.gather.restype = ct.c_bool
    records, trials = [], []
    with ExitStack() as stack:
        files = {}
        for name in sorted({name for group in ranges for name, _, _ in group}):
            f = stack.enter_context((root / name).open("rb", buffering=0))
            # Private mapping permits ctypes to take an address. The native function only reads it.
            mm = stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY))
            files[name] = f, mm, ct.addressof(ct.c_char.from_buffer(mm))
        fixtures = []
        for row, group in zip(sampling, ranges, strict=True):
            layer, experts = row["layer"], row["experts"]
            ref = hashlib.sha256()
            spans = []
            for name, lo, hi in group:
                file, mm, base = files[name]
                assert 0 <= lo < hi <= len(mm)
                raw = os.pread(file.fileno(), hi-lo, lo)
                assert len(raw) == hi-lo
                ref.update(raw)
                for i in range(lo, hi, 4096):
                    _ = mm[i]
                spans.append(Span(base+lo, hi-lo))
            if "sha256" in row and ref.hexdigest() != row["sha256"]:
                raise ValueError(f"model payload differs for layer {layer}, experts {experts}")
            fixtures.append(((Span * len(spans))(*spans), sum(v.length for v in spans), ref.hexdigest()))
            records.append(dict(layer=layer, experts=experts, ranges=group, bytes=fixtures[-1][1], sha256=ref.hexdigest()))
        maximum = max(size for _, size, _ in fixtures)
        banks = [stack.enter_context(mmap.mmap(-1, maximum)) for _ in range(2)]
        ptrs = [ct.addressof(ct.c_char.from_buffer(bank)) for bank in banks]
        for bank in banks:
            bank[:] = bytes(maximum)
        pools = {}
        for width in (2, 4, 8):
            team = lib.make_team(",".join(map(str, cpu_list[:width])).encode())
            pools[width] = team
            stack.callback(lib.drop_team, team)
        def sweep(width, verify):
            for i, (spans, size, expected) in enumerate(fixtures):
                bank = i % 2
                assert lib.gather(pools[width], spans, len(spans), ptrs[bank], size)
                if verify:
                    assert digest(memoryview(banks[bank])[:size]) == expected
        for width in pools:
            sweep(width, True)
        # Each width occupies each order position twice.
        for order in ((2,4,8),(8,4,2),(4,8,2),(2,8,4),(8,2,4),(4,2,8)):
            block = {}
            for width in order:
                before = resource.getrusage(resource.RUSAGE_SELF)
                cpu = time.process_time_ns()
                start = time.perf_counter_ns()
                sweep(width, False)
                wall = time.perf_counter_ns()-start
                used = time.process_time_ns()-cpu
                after = resource.getrusage(resource.RUSAGE_SELF)
                block[str(width)] = dict(wall_ns=wall, cpu_ns=used, minor_faults=after.ru_minflt-before.ru_minflt,
                                         major_faults=after.ru_majflt-before.ru_majflt,
                                         involuntary_switches=after.ru_nivcsw-before.ru_nivcsw)
            trials.append(block)
        for width in pools:
            sweep(width, True)
    measured_bytes = sum(r["bytes"] for r in records)
    totals = {}
    for w in ("2", "4", "8"):
        results = [b[w] for b in trials]
        ratios = [b["4"]["wall_ns"]/b[w]["wall_ns"] for b in trials]
        totals[w] = dict(median_GB_s=median(measured_bytes/r["wall_ns"] for r in results),
                         median_cpu_ms=median(r["cpu_ns"]/1e6 for r in results),
                         median_wall_ms=median(r["wall_ns"]/1e6 for r in results),
                         paired_speedups_vs_four=ratios, median_paired_speedup=median(ratios),
                         major_faults=sum(r["major_faults"] for r in results))
    return dict(sample=records, sample_bytes=measured_bytes, blocks=trials, totals=totals,
                cpu_masks={str(w): cpu_list[:w] for w in (2, 4, 8)}, payloads_verified_before_and_after=True)


def run(short, repo, bench, protocol_path, replay_path, cpus, output):
    visits = short / "retained-transfer/divergence/native-visits"
    sys.path.insert(0, str(visits / "native-homes/backed-slots"))
    from profile_backing import expert_spans, read, set_policy
    sys.path[:0] = [str(visits.parent), str(short / "joint-decode")]
    from device_grants import build_waves
    from mixed_registration import wave_ids
    from traffic import trajectories

    cpu_list = [int(c) for c in cpus.split(",")]
    assert len(set(cpu_list)) == len(cpu_list) == 8 and set(cpu_list) <= os.sched_getaffinity(0)
    native = repo / "crates/memra-engine/src/inkling2_gpu"
    code = {"MEMRA_WAVE_COPY": str(native / "wave_gather_copy.rs"), "MEMRA_WAVE_POOL": str(native / "wave_gather_pool.rs")}
    subprocess.run(["cargo", "build", "--offline", "--release", "--manifest-path", HERE / "Cargo.toml"],
                   env=dict(os.environ, **code), check=True)
    protocol, replay, spec = map(read, (protocol_path, replay_path, short / "descriptors/input.json"))
    assert digest(protocol_path.read_bytes()) == replay["protocol_sha256"]
    prompts, _ = trajectories(bench / "combined-memory-backup/q8-256k", spec)
    selected = [[m["case"] for m in spec["members"]].index(name) for name in protocol["cases"]]
    joint = np.concatenate([prompts[i] for i in selected])
    assert joint.shape == (795, 48, 8) and digest(joint.tobytes()) == replay["prompt_sha256"]
    extents = expert_spans(bench)
    sizes = np.array([[sum(hi-lo for _, lo, hi in extents[l, e]) for e in range(384)] for l in range(48)], dtype="<u4")
    waves = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        assert build_waves(repo, work) == replay["production_source_sha256"]["expert_waves.rs"]
        assert set_policy(visits / "host-budget-layout-90", sizes, work)["policy_sha256"] == replay["arms"]["77"]["policy_sha256"]
        costs = np.fromfile(work / "layout", "<u4").reshape(48, 384)
        for layer in range(48):
            for wave in wave_ids(work, joint[:, layer].ravel(), costs[layer], [], spec["stage"]):
                if wave:
                    waves.append((layer, wave))
    all_bytes = sum(int(sizes[l, ids].sum()) for l, ids in waves)
    assert all_bytes == replay["arms"]["77"]["prompt_bytes"]
    sample = [waves[(2*i+1)*len(waves)//24] for i in range(12)]
    root = bench / "combined-memory-backup/mel-full-source"
    ranges = [[r for expert in ids for r in extents[l, expert]] for l, ids in sample]
    manifest = read(root / "complete.json")
    source_hashes = {entry["path"]: entry["sha256"] for entry in manifest["shards"]}
    sampling = [dict(layer=layer, experts=experts, ranges=group) for (layer, experts), group in zip(sample, ranges, strict=True)]
    measured = measure(HERE / "target/release/libinkling_c4_gather_profile.so", root, sampling, cpu_list)
    result = dict(checkpoint=replay["checkpoint"], policy_sha256=replay["arms"]["77"]["policy_sha256"],
                  prompt_sha256=replay["prompt_sha256"], route_profile_sha256=digest(replay_path.read_bytes()),
                  cpu=platform.processor(), model_name=next(line.split(":", 1)[1].strip() for line in
                      Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
                  source_sha256={Path(s).name:digest(Path(s).read_bytes()) for s in code.values()},
                  rustc=subprocess.check_output(["rustc", "--version"],text=True).strip(), source_shards={name:source_hashes[name] for name in sorted({f for group in ranges for f, _, _ in group})},
                  all_waves=len(waves), all_prompt_bytes=all_bytes, **measured,
                  scope="Native four-user prompt gather on Linux, 12 systematic wave samples, mapped original checkpoint pages warmed before timing. Two alternating ordinary host destination buffers. CPU preparation only. DMA and sponsored hardware timing are separate.")
    temp=output.with_suffix(".pending")
    temp.write_text(json.dumps(result, indent=2)+"\n")
    temp.replace(output)


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:6]), sys.argv[6], Path(sys.argv[7]))
