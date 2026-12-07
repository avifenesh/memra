"""Stage the selected physical checkpoint extents before acquiring the GPU lease."""

import hashlib
import itertools
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from urllib.request import Request, urlopen


def batches(fields):
    ordered = sorted(
        fields.items(), key=lambda item: (item[1]["file"], item[1]["offset"])
    )
    for file, entries in itertools.groupby(ordered, key=lambda item: item[1]["file"]):
        batch = []
        start = previous = 0
        for key, field in entries:
            begin, end = field["offset"], field["offset"] + field["bytes"]
            if batch and (begin - previous > 262144 or end - start > 32 * 1024**2):
                yield file, start, previous, batch
                batch = []
            if not batch:
                start = begin
            batch.append((key, field))
            previous = end
        if batch:
            yield file, start, previous, batch


def slices(data, start, batch):
    result = {}
    view = memoryview(data)
    for key, item in batch:
        lo = item["offset"] - start
        raw = view[lo : lo + item["bytes"]]
        if (
            len(raw) != item["bytes"]
            or hashlib.sha256(raw).hexdigest() != item["sha256"]
        ):
            raise ValueError(f"physical extent mismatch for {key}")
        result[key] = raw
    return result


def prepare(meta, root, directories, progress, allow_network=True):
    root.mkdir(exist_ok=True, parents=True)
    fields = meta["fields"]
    paths = {k: root / v["sha256"] for k, v in fields.items()}
    pending = {}
    for k, v in fields.items():
        p = paths[k]
        if (
            not p.is_file()
            or p.stat().st_size != v["bytes"]
            or hashlib.sha256(p.read_bytes()).hexdigest() != v["sha256"]
        ):
            pending[k] = v

    def acquire(task):
        shard, lo, hi, group = task
        for directory in directories:
            try:
                with (directory / shard).open("rb") as f:
                    f.seek(lo)
                    parts = slices(f.read(hi - lo), lo, group)
                source = "local"
                break
            except (FileNotFoundError, ValueError):
                continue
        else:
            if not allow_network:
                raise FileNotFoundError(f"missing verified {shard} bytes {lo}..{hi}")
            source = "publisher"
            url = f"https://huggingface.co/mel-bw/Inkling-2-Small-EXL3-3.17bpw/resolve/{meta['revision']}/{shard}"
            for attempt in range(4):
                try:
                    req = Request(
                        f"{url}?memra_range={lo}-{hi - 1}&attempt={attempt}",
                        headers={
                            "Range": f"bytes={lo}-{hi - 1}",
                            "Accept-Encoding": "identity",
                        },
                    )
                    with urlopen(req, timeout=45) as response:
                        if response.status != 206 or not re.fullmatch(
                            rf"bytes {lo}-{hi - 1}/[0-9]+",
                            response.headers.get("Content-Range", ""),
                        ):
                            raise ValueError(
                                f"publisher returned an incorrect range for {shard}"
                            )
                        raw = response.read(hi - lo + 1)
                        if len(raw) != hi - lo:
                            raise EOFError(f"incomplete range for {shard}")
                        parts = slices(raw, lo, group)
                    break
                except (OSError, ValueError, EOFError, IncompleteRead):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
        for key, raw in parts.items():
            target = paths[key]
            # Scales and multiplier tensors can share a digest across workers.
            if (
                not target.exists()
                or hashlib.sha256(target.read_bytes()).hexdigest() != target.name
            ):
                temp = target.with_name(f"{target.name}.{shard}.{lo}.pending")
                temp.write_bytes(raw)
                os.replace(temp, target)
        return source, sum(v["bytes"] for _, v in group)

    totals = {"local": 0, "publisher": 0}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (source, n) in enumerate(pool.map(acquire, batches(pending)), 1):
            totals[source] += n
            if i % 32 == 0:
                progress(totals.copy())
    progress(totals.copy())
    return paths, totals
