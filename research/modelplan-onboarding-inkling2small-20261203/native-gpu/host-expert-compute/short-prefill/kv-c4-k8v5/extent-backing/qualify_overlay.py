"""Verify selected host experts from the publisher's sealed ranges, then open the overlay with Memra."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np

from study import merge, read, save, sha


def intersections(lo, hi, spans):
    return [(max(lo, a), min(hi, b)) for a, b in spans if a < hi and b > lo]


def write_at(fd, offset, data):
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, offset)
        if not n:
            raise OSError("short sparse-base write")
        offset += n
        view = view[n:]


def verify_source_ranges(fd, spans):
    digest = hashlib.sha256()
    for lo, hi in spans:
        pos = lo
        while pos < hi:
            data = os.pread(fd, min(hi - pos, 4 << 20), pos)
            if not data:
                raise EOFError("short sparse source read")
            digest.update(data)
            pos += len(data)
    return digest.hexdigest()


def fetch_range(revision, name, size, lo, hi, expected):
    url = f"https://huggingface.co/mel-bw/Inkling-2-Small-EXL3-3.17bpw/resolve/{revision}/{name}?range={lo}-{hi}"
    request = Request(url, headers={"Range": f"bytes={lo}-{hi-1}", "Accept-Encoding": "identity"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=90) as response:
                if response.status != 206 or response.headers["Content-Range"] != f"bytes {lo}-{hi-1}/{size}":
                    raise ValueError("publisher response did not contain the requested range")
                data = response.read(hi - lo + 1)
            if len(data) != hi-lo or hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("publisher range failed length or SHA-256 verification")
            return data
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def restore_shard(base, logs, revision, name, wanted, proof, home, store):
    spans = merge(wanted)
    path = logs / (name + ".json")
    with (base / name).open("r+b", buffering=0) as dest:
        fd = dest.fileno()
        if path.is_file():
            old = read(path)
            if old["spans"] == spans and verify_source_ranges(fd, spans) == old["payload_sha256"]:
                return old
        combined = hashlib.sha256()
        wire = 0
        requests = 0
        if home:
            pack = store / (home["host_sha256"] + ".pack")
            with pack.open("rb", buffering=0) as stream:
                assert os.fstat(stream.fileno()).st_size == home["host_bytes"]
                assert hashlib.file_digest(stream, "sha256").hexdigest() == home["host_sha256"]
                ranges = home["ranges"]
                ends = [end for _, end in ranges]
                packed_starts = np.cumsum([0] + [b-a for a,b in ranges[:-1]]).tolist()
                for lo, hi in spans:
                    pos = lo
                    while pos < hi:
                        j = bisect_right(ends, pos)
                        x, y = ranges[j]
                        assert x <= pos < y
                        n = min(y - pos, hi - pos)
                        data = os.pread(stream.fileno(), n, packed_starts[j] + pos - x)
                        assert len(data) == n
                        write_at(fd, pos, data)
                        combined.update(data)
                        pos += n
        else:
            restored = []
            for lo, hi, digest in proof["host"]["ranges"]:
                parts = intersections(lo, hi, spans)
                if not parts:
                    continue
                data = fetch_range(revision, name, proof["bytes"], lo, hi, digest)
                wire += len(data)
                requests += 1
                for a, b in parts:
                    part = memoryview(data)[a-lo:b-lo]
                    write_at(fd, a, part)
                    combined.update(part)
                    restored.append([a, b])
            assert merge(restored) == spans
        os.fsync(fd)
        assert combined.hexdigest() == verify_source_ranges(fd, spans)
        result = dict(file=name, spans=spans, payload_sha256=combined.hexdigest(),
                      selected_bytes=sum(b-a for a,b in spans), wire_bytes=wire, requests=requests,
                      verified_pack_sha256=home["host_sha256"] if home else None)
        save(path, result)
        print(name, result["selected_bytes"], result["wire_bytes"], flush=True)
        return result


def main(root, backing, headers, helper, store, binary, cached_sample):
    sys.path.insert(0, str(helper))
    from file_backing import pack_selected
    policy = read(root / "whole.json")
    ledger = read(backing / "control/range-ledger.json")
    physical = read(backing / "candidate/placement.json")
    info = {r["file"]: r for r in physical["shards"]}
    assert ledger["revision"] == physical["revision"] == policy["checkpoint"]
    packs = {r["file"]: r for arm in ("control", "candidate")
             for r in read(backing / arm / "host-pack-plan.json")["objects"]}
    with np.load(root / "expert-ranges.npz", allow_pickle=False) as g:
        assert sha(root / "expert-ranges.npz") == policy["geometry_sha256"]
        runs, files = g["runs"], g["files"].tolist()
        header_digests = dict(zip(files, g["header_sha"].tolist(), strict=True))
    chosen = policy["disk_backed_experts"]
    if cached_sample:
        eligible = [v for v in chosen if all(files[f] in packs for f, _, _ in runs[tuple(v)])]
        chosen = [eligible[i] for i in np.linspace(0, len(eligible)-1, 6, dtype=int)]
    subdir = root / ("sample-materialization" if cached_sample else "full-materialization")
    base, logs = subdir / "base", subdir / "shards"
    base.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    with (subdir / "qualify.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shutil.copyfile(headers / "model.safetensors.index.json", base / "model.safetensors.index.json")
        assert sha(base / "model.safetensors.index.json") == ledger["publisher_index_sha256"]
        for name, row in info.items():
            data = (headers / (name + ".metadata")).read_bytes()
            assert hashlib.sha256(data).hexdigest() == ledger["objects"][name]["metadata_sha256"]
            path = base / name
            with path.open("r+b" if path.exists() else "w+b", buffering=0) as stream:
                stream.truncate(row["bytes"])
                pos = 0
                for a, b in row["header_and_marker_ranges"]:
                    write_at(stream.fileno(), a, data[pos:pos+b-a])
                    pos += b-a
                assert pos == len(data)
        wanted = defaultdict(list)
        for pair in chosen:
            for f, lo, hi in runs[tuple(pair)]:
                wanted[files[f]].append((int(lo), int(hi)))
        def fetch(item):
            name, ranges = item
            return restore_shard(base, logs, ledger["revision"], name, ranges, ledger["objects"][name],
                                 packs.get(name), store)
        with ThreadPoolExecutor(max_workers=3) as pool:
            records = list(pool.map(fetch, sorted(wanted.items())))
        selected = {}
        for pair in chosen:
            entry = []
            for f, lo, hi in runs[tuple(pair)]:
                name, lo, hi = files[f], int(lo), int(hi)
                with (base / name).open("rb") as stream:
                    expected = verify_source_ranges(stream.fileno(), [(lo, hi)])
                entry.append([name, lo, hi-lo, expected])
            selected[tuple(pair)] = {"ranges": entry}
        size = sum(r["selected_bytes"] for r in records)
        if not cached_sample:
            assert size == policy["overlay_expert_payload_bytes"]
        ids = subdir / "ids.txt"
        ids.write_text("".join(f"{l} {e}\n" for l,e in chosen))
        with tempfile.TemporaryDirectory(dir=subdir) as temp:
            dest = Path(temp) / "overlay"
            dest.mkdir()
            stats = pack_selected(base, dest, selected, header_digests, size)
            result = subprocess.check_output([binary, base, dest, ids], text=True).strip()
            assert result == f"{len(chosen)} {size}"
            if cached_sample:
                shard = dest / "experts.safetensors"
                with shard.open("r+b", buffering=0) as stream:
                    length = int.from_bytes(stream.read(8), "little")
                    layout = json.loads(stream.read(length))
                    start = 8 + length + next(v["data_offsets"][0] for k,v in layout.items() if k.endswith(".trellis"))
                    byte = os.pread(stream.fileno(), 1, start)
                    write_at(stream.fileno(), start, bytes([byte[0]^1]))
                manifest = dest / "memra-exl3-expert-overlay.json"
                seal = read(manifest)
                seal["shards"][shard.name]["sha256"] = sha(shard)
                save(manifest, seal)
                rejection = subprocess.run([binary, base, dest, ids], capture_output=True, text=True)
                assert rejection.returncode != 0 and "backing tensor differs from base checkpoint" in rejection.stderr
                with shard.open("r+b", buffering=0) as stream:
                    write_at(stream.fileno(), start, byte)
                seal["shards"][shard.name]["sha256"] = sha(shard)
                assert seal["shards"][shard.name]["sha256"] == stats["shard_sha256"]
                save(manifest, seal)
                assert subprocess.check_output([binary, base, dest, ids], text=True).strip() == result
            if not (subdir / "verified-overlay").exists():
                dest.rename(subdir / "verified-overlay")
            else:
                assert sha(subdir / "verified-overlay/memra-exl3-expert-overlay.json") == sha(dest / "memra-exl3-expert-overlay.json")
        report = dict(checkpoint=policy["checkpoint"], policy_sha256=sha(root/"whole.json"),
                      native_parent="a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e", native_checker_sha256=sha(binary),
                      files={r["file"]: {k:v for k,v in r.items() if k not in ("spans","file")} for r in records},
                      native_bound_experts=len(chosen), all_twelve_planes_disk_backed=True,
                      contiguous_weight_span_per_expert=True, checked_weights_bytes=size,
                      recomputed_receipt_corruption_rejected=cached_sample, **stats)
        save(root / ("sample-verification.json" if cached_sample else "full-verification.json"), report)
        print("Native binding verified", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "backing", "headers", "helper", "store", "binary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cached-sample", action="store_true")
    main(**vars(parser.parse_args()))
