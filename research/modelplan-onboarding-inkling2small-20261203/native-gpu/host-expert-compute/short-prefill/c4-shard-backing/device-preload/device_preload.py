"""Reuse authenticated device-weight ranges between cold model loads of the same checkpoint."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import time

from host_pack import capture, copy_ranges, pack_path


def pack_entry(entry):
    # The packed stream format is the same for host and device weight fields.
    return dict(
        entry, host_bytes=entry["device_bytes"], host_sha256=entry["device_sha256"]
    )


def matches(row, entry):
    return (
        not row.get("publisher")
        and row["sha256"] == entry["source_sha256"]
        and row["bytes"] == entry["source_bytes"]
        and row["device_ranges"] == entry["ranges"]
        and row["header_and_marker_ranges"] == entry["metadata_ranges"]
    )


def restore(cache, destination, entry):
    start = time.monotonic()
    pack = pack_path(cache, pack_entry(entry))
    ranges = entry["ranges"]
    if not pack.is_file():
        return None
    with pack.open("rb") as src, destination.open("r+b", buffering=0) as dst:
        if (
            os.fstat(src.fileno()).st_size != entry["device_bytes"]
            or os.fstat(dst.fileno()).st_size != entry["source_bytes"]
        ):
            raise ValueError("unexpected packed extent or checkpoint file size")
        payload = copy_ranges(src.fileno(), ranges, dst.fileno(), packed_input=True)
        if payload != (entry["device_sha256"], entry["device_bytes"]):
            raise ValueError("stored device payload digest differs")
        if (
            copy_ranges(dst.fileno(), entry["metadata_ranges"])[0]
            != entry["metadata_sha256"]
        ):
            raise ValueError("destination metadata digest differs")
        combined = (
            sorted(entry["metadata_ranges"] + ranges)
            if entry["original_mode"] == "whole"
            else ranges
        )
        if copy_ranges(dst.fileno(), combined) != (
            entry["retained_sha256"],
            entry["retained_bytes"],
        ):
            raise ValueError(
                "device preload readback differs from authenticated original load"
            )
    return dict(
        file=entry["file"],
        publisher_sha256=entry["source_sha256"],
        retained_sha256=entry["retained_sha256"],
        retained_bytes=entry["retained_bytes"],
        metadata_sha256=entry["metadata_sha256"],
        device_payload_sha256=entry["device_sha256"],
        pack_bytes=entry["device_bytes"],
        transfer_mode="verified_device_pack",
        wire_bytes=0,
        requests=0,
        elapsed_s=time.monotonic() - start,
    )


@contextmanager
def use_device_packs(model, cache, plan, workers=1):
    original = model.fill_wave
    outcome = {}
    entries = {e["file"]: e for e in plan["objects"]}
    assert (
        len(entries) == len(plan["objects"])
        and sum(e["device_bytes"] for e in entries.values())
        == plan["packed_bytes"]
        <= plan["budget_bytes"]
    )

    def stage(base, directory, physical, side, progress, nonweight):
        if side != "device" or physical["revision"] != plan["checkpoint"]:
            return original(base, directory, physical, side, progress, nonweight)
        eligible = [
            entries[r["file"]]
            for r in physical["shards"]
            if r["file"] in entries and matches(r, entries[r["file"]])
        ]
        cached = {}
        fallback = {}
        captured = {}

        def replay(e):
            try:
                return e["file"], restore(cache, directory / e["file"], e), None
            except (OSError, EOFError, ValueError) as exc:
                return e["file"], None, str(exc)

        begin = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, receipt, error in pool.map(replay, eligible):
                if receipt is not None:
                    cached[name] = receipt
                if error is not None:
                    fallback[name] = error
        replay_s = time.monotonic() - begin
        remaining = dict(
            physical,
            shards=[
                dict(r, device_ranges=[]) if r["file"] in cached else r
                for r in physical["shards"]
            ],
        )
        if cached:
            progress(dict(cached))
        fetched = original(
            base,
            directory,
            remaining,
            side,
            lambda rows: progress({**cached, **rows}),
            nonweight,
        )
        proofs = {**fetched["objects"], **cached}
        for e in eligible:
            name = e["file"]
            if name in cached:
                continue
            proof = proofs[name]
            assert proof["publisher_sha256"] == e["source_sha256"]
            try:
                t = time.monotonic()
                capture(directory / name, cache, pack_entry(e))
                captured[name] = time.monotonic() - t
            except (OSError, EOFError, ValueError) as exc:
                fallback[name] = str(exc)
        outcome.update(
            selected=list(entries),
            replayed=list(cached),
            captured=captured,
            fallback=fallback,
            replay_s=replay_s,
            elapsed_s=time.monotonic() - begin,
            avoided_wire_bytes=sum(entries[n]["observed_wire_bytes"] for n in cached),
            actual_wire_bytes=sum(r.get("wire_bytes", 0) for r in proofs.values()),
        )
        progress(proofs)
        return dict(fetched, objects=proofs)

    model.fill_wave = stage
    try:
        yield outcome
    finally:
        model.fill_wave = original
