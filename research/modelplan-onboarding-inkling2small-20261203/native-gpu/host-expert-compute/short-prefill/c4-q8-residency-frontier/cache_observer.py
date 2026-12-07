"""Check whether backing-page residency and storage faults are observable on the serving filesystem."""

import ctypes
import json
import mmap
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time
import zlib


def resident(path):
    started = time.perf_counter_ns()
    n = path.stat().st_size
    pages = (n + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vector = (ctypes.c_ubyte * pages)()
    libc = ctypes.CDLL(None, use_errno=True)
    with (
        path.open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mapping,
    ):
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        if libc.mincore(ctypes.c_void_p(ptr), ctypes.c_size_t(n), vector) != 0:
            raise OSError(ctypes.get_errno(), "mincore")
    return dict(
        bytes=n,
        pages=pages,
        resident_pages=bytes(vector)
        .translate(bytes(i & 1 for i in range(256)))
        .count(b"\1"),
        elapsed_ms=(time.perf_counter_ns() - started) / 1e6,
    )


def counters():
    stats = resource.getrusage(resource.RUSAGE_SELF)
    io = dict(z.split(": ") for z in Path("/proc/self/io").read_text().splitlines())
    return dict(
        minor=stats.ru_minflt,
        major=stats.ru_majflt,
        storage_read_bytes=int(io["read_bytes"]),
    )


def main(root):
    rows = []
    size = 8 << 20
    with tempfile.TemporaryDirectory(dir=root, prefix="backing-observe-") as temp:
        p = Path(temp) / "sample"
        buf = os.urandom(size)
        digest = zlib.crc32(buf)
        with p.open("wb") as file:
            file.write(buf)
            file.flush()
            os.fsync(file.fileno())
        for i in range(3):
            with p.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            for arm in ("after_drop", "after_read"):
                pre = resident(p)
                a = counters()
                with (
                    p.open("rb") as f,
                    mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as view,
                ):
                    started = time.perf_counter_ns()
                    assert zlib.crc32(view) == digest
                    ms = (time.perf_counter_ns() - started) / 1e6
                b = counters()
                post = resident(p)
                rows.append(
                    dict(
                        attempt=i,
                        arm=arm,
                        pre=pre,
                        post=post,
                        scan_ms=ms,
                        delta={k: b[k] - v for k, v in a.items()},
                    )
                )
    active = []
    for path in root.glob(
        "memra-mel-*/model-*/complete-expert-overlay/experts.safetensors"
    ):
        try:
            info = resident(path)
        except FileNotFoundError:
            continue
        active.append(dict(serving_directory=path.parent.parent.parent.name, **info))
    cold = [r for r in rows if r["arm"] == "after_drop"]
    warm = [r for r in rows if r["arm"] == "after_read"]
    return dict(
        probe_bytes=size,
        page_size=mmap.PAGESIZE,
        trials=rows,
        detected_eviction=all(
            r["pre"]["resident_pages"] < r["pre"]["pages"] // 2 for r in cold
        ),
        detected_warm_residency=all(
            r["pre"]["resident_pages"] == r["pre"]["pages"] for r in warm
        ),
        observed_positive_storage_reads=any(
            r["delta"]["storage_read_bytes"] > 0 for r in cold
        ),
        observed_positive_major_faults=any(r["delta"]["major"] > 0 for r in cold),
        active_serving_overlays=active,
        free_disk_bytes=shutil.disk_usage(root).free,
        scope="Short advisory-eviction calibration on the serving filesystem plus residency-only observations of existing expert overlays. A reported lack of evictions does not measure storage service. GPU leases, model backing files and their cache state are untouched.",
    )


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
