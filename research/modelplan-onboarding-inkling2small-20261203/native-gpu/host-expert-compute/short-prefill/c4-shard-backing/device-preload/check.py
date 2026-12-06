"""Use original Mel weights and fresh sparse destinations to test cached device preload readback and timing."""

import hashlib
import itertools
import json
from pathlib import Path
import os
import subprocess
from contextlib import contextmanager
from unittest.mock import patch
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


@contextmanager
def isolated_tmpfs():
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        subprocess.run(
            [
                "mount",
                "-t",
                "tmpfs",
                "-o",
                "size=24G",
                "memra-device-preload-check",
                folder,
            ],
            check=True,
        )
        try:
            yield Path(folder)
        finally:
            subprocess.run(["umount", folder], check=True)


def run(bench, short, output):
    if os.geteuid() != 0:
        subprocess.run(
            [
                "unshare",
                "-Urnm",
                sys.executable,
                __file__,
                str(bench),
                str(short),
                str(output),
            ],
            check=True,
        )
        return
    sys.path.insert(0, str(bench / "verified-host-packs/reference"))
    import mel_waves
    import verified_ranges

    sys.path.insert(0, str(short / "sharding/wave-cache"))
    from device_preload import use_device_packs
    from host_pack import copy_ranges
    from plan import select

    plan = json.loads((HERE / "plan.json").read_bytes())
    src = bench / "combined-memory-backup/mel-full-source"
    assert all(
        select(rows, b)
        == min(
            (
                (
                    -sum(r[2] for r in subset),
                    sum(r[1] for r in subset),
                    tuple(r[0] for r in subset),
                )
                for size in range(len(rows) + 1)
                for subset in itertools.combinations(rows, size)
                if sum(r[1] for r in subset) <= b
            )
        )[2]
        for rows in [[("a", 3, 9), ("b", 4, 9), ("c", 2, 1), ("d", 4, 9), ("e", 2, 3)]]
        for b in range(16)
    )
    physical = json.loads((HERE.parent / "control/placement.json").read_bytes())
    names = {e["file"] for e in plan["objects"]}
    extra = next(
        r["file"] for r in physical["shards"] if r["file"] == "model-00022.safetensors"
    )
    measured = names | {extra}
    selected_rows = [r for r in physical["shards"] if r["file"] in measured]
    pages = sum(r["device_tmpfs_page_bytes"] for r in selected_rows)
    subset = dict(
        physical,
        shards=selected_rows,
        retained_tmpfs_pages=dict(physical["retained_tmpfs_pages"], device=pages),
    )
    original_rows = json.loads((HERE / "transfer-source.json").read_bytes())["phases"][
        "device"
    ]["shards"]
    ledger = json.loads((HERE.parent / "control/range-ledger.json").read_bytes())
    choices = {"shards": {name: {"device": {"mode": "whole"}} for name in measured}}
    fetched = []
    history = []

    def fetch(base, directory, r, side):
        name = r["file"]
        fetched.append(name)
        seal = ledger["objects"][name]["device"]
        prior = original_rows[name]
        with (
            (src / name).open("rb") as stream,
            (directory / name).open("r+b") as target,
        ):
            assert copy_ranges(
                stream.fileno(), r["device_ranges"], target.fileno()
            ) == (seal["retained_sha256"], seal["retained_bytes"])
            assert copy_ranges(
                target.fileno(),
                sorted(r["header_and_marker_ranges"] + r["device_ranges"]),
            ) == (prior["retained_sha256"], prior["retained_bytes"])
        return dict(
            file=name,
            publisher_sha256=r["sha256"],
            retained_sha256=prior["retained_sha256"],
            retained_bytes=prior["retained_bytes"],
        )

    def original(base, directory, layout, side, progress, nonweight):
        if side == "host":
            return "original_host_path"
        with patch.object(mel_waves, "fetch_row", fetch):
            return verified_ranges.fill(
                ledger, choices, base, directory, layout, side, progress, nonweight
            )

    model = SimpleNamespace(fill_wave=original)
    with tempfile.TemporaryDirectory(dir=bench) as temp:
        cache = Path(temp) / "cache"
        for label, workers in [
            ("cold", 1),
            ("warm-1a", 1),
            ("warm-2a", 2),
            ("warm-2b", 2),
            ("warm-1b", 1),
            ("corrupt", 1),
        ]:
            with isolated_tmpfs() as directory:
                nonweight = mel_waves.tmpfs_used(directory)
                for r in subset["shards"]:
                    with (
                        (directory / r["file"]).open("wb") as dst,
                        (src / r["file"]).open("rb") as source,
                    ):
                        dst.truncate(r["bytes"])
                        copy_ranges(
                            source.fileno(), r["header_and_marker_ranges"], dst.fileno()
                        )
                if label == "corrupt":
                    victim = plan["objects"][0]
                    p = cache / (victim["device_sha256"] + ".pack")
                    with p.open("r+b") as f:
                        old = f.read(1)
                        f.seek(0)
                        f.write(bytes([old[0] ^ 255]))
                fetched.clear()
                events = []
                with use_device_packs(model, cache, plan, workers) as report:
                    assert (
                        model.fill_wave(
                            "", directory, subset, "host", lambda _: None, 0
                        )
                        == "original_host_path"
                    )
                    result = model.fill_wave(
                        "",
                        directory,
                        subset,
                        "device",
                        lambda r: events.append(set(r)),
                        nonweight,
                    )
                assert (
                    model.fill_wave is original
                    and events[-1] == measured
                    and set(result["objects"]) == measured
                    and result["allocated_payload_and_metadata_bytes"] == pages
                )
                if label == "cold":
                    assert set(report["captured"]) == names and not report["replayed"]
                elif label == "corrupt":
                    assert (
                        set(fetched) == {victim["file"], extra}
                        and set(report["fallback"]) == {victim["file"]}
                        and set(report["captured"]) == {victim["file"]}
                    )
                else:
                    assert (
                        fetched == [extra]
                        and not report["fallback"]
                        and set(report["replayed"]) == names
                        and report["actual_wire_bytes"]
                        == original_rows[extra]["wire_bytes"]
                    )
                assert all(
                    result["objects"][e["file"]]["retained_sha256"]
                    == e["retained_sha256"]
                    for e in plan["objects"]
                )
                history.append(dict(label=label, workers=workers, **report))
                print(label, round(report["replay_s"], 3), flush=True)
        assert (
            sum(p.stat().st_size for p in cache.glob("*.pack")) == plan["packed_bytes"]
        )
    row = dict(
        checkpoint=plan["checkpoint"],
        fixture="Original Mel checkpoint files on Linux; independent sparse tmpfs destination per trial. GPU visibility disabled. Cold publisher reads substituted by local original file reads.",
        plan_sha256=hashlib.sha256((HERE / "plan.json").read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(
            (HERE / "device_preload.py").read_bytes()
        ).hexdigest(),
        packed_bytes=plan["packed_bytes"],
        verified_tmpfs_page_charge_bytes=pages,
        uncached_shard=extra,
        trials=history,
        all_six_real_shards_verified=True,
        corrupt_full_size_pack_repaired=True,
        host_path_preserved=True,
    )
    output.write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
