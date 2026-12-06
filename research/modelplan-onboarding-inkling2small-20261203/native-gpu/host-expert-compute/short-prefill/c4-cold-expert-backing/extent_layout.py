"""Stage and authenticate byte-identical cold experts before the standard serving handoff."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from file_backing import pack_selected
from whole_publisher import fill_wave
from serving_helpers import read, save, sha


def make_overlay(here, base, dest, expected):
    selection = read(here / "trained-weights.json")
    assert sha(here / "trained-weights.json") == expected["policy_sha256"]
    assert sha(here / "expert-ranges.npz") == selection["geometry_sha256"]
    entries = {}
    with np.load(here / "expert-ranges.npz", allow_pickle=False) as g:
        files, runs = g["files"].tolist(), g["runs"]
        hashes = dict(zip(files, g["header_sha"].tolist(), strict=True))
    for layer, expert in selection["disk_backed_experts"]:
        spans = []
        for f, lo, hi in runs[layer, expert]:
            name, lo, hi = files[f], int(lo), int(hi)
            digest = hashlib.sha256()
            with (base / name).open("rb", buffering=0) as stream:
                pos = lo
                while pos < hi:
                    block = os.pread(stream.fileno(), min(hi-pos, 4 << 20), pos)
                    if not block:
                        raise EOFError(f"incomplete authenticated boot tensor {name}+{pos}")
                    digest.update(block)
                    pos += len(block)
            spans.append([name, lo, hi-lo, digest.hexdigest()])
        entries[layer, expert] = {"ranges": spans}
    assert not dest.exists() and base.stat().st_dev != dest.parent.stat().st_dev
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        candidate = Path(temp) / "overlay"
        candidate.mkdir()
        proof = pack_selected(base, candidate, entries, hashes, selection["overlay_expert_payload_bytes"])
        for key in ("count", "planes", "payload_bytes", "backing_file_bytes", "shard_sha256"):
            assert proof[key] == expected[key], key
        candidate.rename(dest)
    return proof


@contextmanager
def layout(here, dest, engine, loader, model):
    physical_path = here / "staged-placement.json"
    plan = read(physical_path)
    stages = read(here / "extent-stages.json")
    qualified = read(here / "overlay-qualified.json")
    assert sha(physical_path) == stages["placement_sha256"] and plan["required_file_backing"] == []
    assert qualified["checkpoint"] == stages["checkpoint"] == plan["revision"]
    assert qualified["policy_sha256"] == stages["policy_sha256"]
    rules = here / "expert-policy.json"
    assert read(rules)["device_resident_ids"] == plan["device_resident_ids"]
    runtime = dest / "runtime"
    runtime.mkdir()
    (runtime / "visit-retention.native").symlink_to((here / "visit-retention.native").resolve())
    (runtime / "policy.json").symlink_to(rules.resolve())
    (runtime / "cache-format").write_text("k8v5")
    for source, name in (("extent-launcher", "inkling2-exl3"), ("host-budget-launcher", "cache-launcher")):
        shutil.copyfile(here / source, runtime / name)
        (runtime / name).chmod(0o755)
    previous = engine.HERE, loader.HERE, model.PLAN, model.MODEL, model.fill_wave
    backing = dest / "complete-expert-overlay"
    def stage(url, base, selected, wave, progress, nonweight):
        proof = fill_wave(url, base, selected, wave, progress, nonweight)
        assert proof["allocated_payload_and_metadata_bytes"] == stages["page_bytes"][wave]
        if wave == "device":
            save(dest / "overlay-build.json", make_overlay(here, base, backing, qualified))
        return proof
    try:
        engine.HERE, loader.HERE, model.PLAN, model.fill_wave = runtime, runtime, physical_path, stage
        yield plan
    finally:
        engine.HERE, loader.HERE, model.PLAN, model.MODEL, model.fill_wave = previous
        if backing.is_dir():
            shutil.rmtree(backing)
