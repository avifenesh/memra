"""Authenticate published shards and retain one planned set of physical weight ranges in tmpfs."""

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import IncompleteRead
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

BLOCK = 4 << 20


def write_all(fd, data, offset):
    while data:
        size = os.pwrite(fd, data, offset)
        if size == 0:
            raise OSError("write made no progress")
        data = data[size:]
        offset += size


def transfer_ranges(source, dest, ranges, hasher=None):
    for lo, hi in ranges:
        while lo < hi:
            buf = os.pread(source, min(hi - lo, BLOCK), lo)
            if not buf:
                raise EOFError("source range ended early")
            if dest is not None:
                write_all(dest, memoryview(buf), lo)
            if hasher is not None:
                hasher.update(buf)
            lo += len(buf)


def restore_metadata(model, fixture, rows):
    for row in rows:
        path = model / row["file"]
        # Truncation releases the old tmpfs pages while preserving the inode of the frozen native mmap.
        with (
            path.open("wb", buffering=0) as dest,
            (fixture / row["file"]).open("rb", buffering=0) as source,
        ):
            dest.truncate(row["bytes"])
            transfer_ranges(
                source.fileno(), dest.fileno(), row["header_and_marker_ranges"]
            )


def fetch_row(base_url, model, row, wave):
    name = row["file"]
    publisher = row.get("publisher")
    if publisher is None:
        size, expected, url = row["bytes"], row["sha256"], f"{base_url}/{name}"
        spans = [
            (lo, hi, lo)
            for lo, hi in sorted(
                row["header_and_marker_ranges"] + row[wave + "_ranges"]
            )
        ]
    else:
        size, expected, url = publisher["bytes"], publisher["sha256"], publisher["url"]
        spans = publisher[wave + "_spans"]
    ends = [hi for lo, hi, _ in spans]
    if any(
        not 0 <= lo < hi <= size or not 0 <= dest <= row["bytes"] - (hi - lo)
        for lo, hi, dest in spans
    ) or any(
        a[1] > b[0] or a[2] + a[1] - a[0] > b[2] for a, b in zip(spans, spans[1:])
    ):
        raise ValueError("invalid wave bounds for " + name)
    dest_spans = [(dest, dest + hi - lo) for lo, hi, dest in spans]
    upstream = hashlib.sha256()
    kept = hashlib.sha256()
    offset = 0
    path = model / name
    with path.open("r+b", buffering=0) as dest:
        for attempt in range(5):
            req = Request(
                f"{url}?memra_wave={wave}&offset={offset}&attempt={attempt}",
                headers={
                    "Range": f"bytes={offset}-{size - 1}",
                    "Accept-Encoding": "identity",
                },
            )
            try:
                with urlopen(req, timeout=90) as resp:
                    if (
                        resp.status != 206
                        or resp.headers.get("Content-Range")
                        != f"bytes {offset}-{size - 1}/{size}"
                    ):
                        raise ValueError("incorrect upstream range for " + name)
                    while offset < size:
                        buf = resp.read(min(BLOCK, size - offset))
                        if not buf:
                            raise EOFError("incomplete upstream shard")
                        end = offset + len(buf)
                        view = memoryview(buf)
                        upstream.update(view)
                        i = bisect_right(ends, offset)
                        while i < len(spans) and spans[i][0] < end:
                            begin, hi, target = spans[i]
                            lo = max(begin, offset)
                            hi = min(hi, end)
                            selected = view[lo - offset : hi - offset]
                            write_all(dest.fileno(), selected, target + lo - begin)
                            kept.update(selected)
                            i += 1
                        offset = end
                break
            except (
                TimeoutError,
                ConnectionError,
                IncompleteRead,
                URLError,
                EOFError,
            ) as exc:
                if attempt == 4:
                    raise
                print(f"{wave} {name} resume at {offset}: {exc}", flush=True)
        if offset != size or upstream.hexdigest() != expected:
            raise ValueError("published object SHA-256 mismatch for " + name)
        readback = hashlib.sha256()
        transfer_ranges(dest.fileno(), None, dest_spans, readback)
        if readback.digest() != kept.digest():
            raise ValueError("retained bytes differ from verified stream for " + name)
    return {
        "file": name,
        "publisher_sha256": upstream.hexdigest(),
        "retained_sha256": kept.hexdigest(),
        "retained_bytes": sum(hi - lo for lo, hi in dest_spans),
    }


def tmpfs_used(path):
    fs = os.statvfs(path)
    return (fs.f_blocks - fs.f_bfree) * fs.f_frsize


def fill_wave(base_url, model, plan, wave, progress, nonweight_bytes):
    rows = [r for r in plan["shards"] if r[wave + "_ranges"]]
    proofs = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(fetch_row, base_url, model, r, wave): r for r in rows}
        for future in as_completed(futures):
            got = future.result()
            proofs[got["file"]] = got
            progress(proofs)
    # The sponsored tmpfs reports a sparse inode's logical length in st_blocks. Its private mount charges touched pages.
    actual = tmpfs_used(model) - nonweight_bytes
    expected = sum(row[wave + "_tmpfs_page_bytes"] for row in plan["shards"])
    if actual != expected:
        raise ValueError(
            f"{wave} expected {expected} allocated weight and metadata bytes, measured {actual}"
        )
    return {"objects": proofs, "allocated_payload_and_metadata_bytes": actual}
