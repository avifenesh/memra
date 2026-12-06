"""Build host-pack deltas for both file-backed shards and exercise Memra's sparse preload reader."""

import argparse
from pathlib import Path
import sys

from study import read, save, sha


def qualify(helpers, bench, original, loader):
    sys.path.insert(0, str(helpers))
    from check_file_home import exercise
    from host_pack import capture, copy_ranges, pack_path
    from variant_pack import slices_for

    # Intersect each new requested run with the gaps in the old pack. A stock run
    # can span many disconnected new runs, so its cursor must survive each gap.
    def additional(requested, stock):
        extra = []
        j = 0
        for lo, hi in requested:
            pos = lo
            while pos < hi:
                while j < len(stock) and stock[j][1] <= pos:
                    j += 1
                if j == len(stock) or stock[j][0] >= hi:
                    extra.append([pos, hi])
                    break
                if pos < stock[j][0]:
                    extra.append([pos, stock[j][0]])
                pos = min(hi, stock[j][1])
        return extra

    qual = read(loader / "qualification.json")
    physical = read(loader / "placement.json")
    ledger = read(loader / "range-ledger.json")
    original_manifest = read(original / "host-pack-plan.json")
    cache = bench / "verified-host-packs"
    source = bench / "combined-memory-backup/mel-full-source"
    assert qual["policy_sha256"] == sha(loader / "policy.json")
    assert qual["placement_sha256"] == sha(loader / "placement.json")
    assert qual["range_ledger_sha256"] == sha(loader / "range-ledger.json")
    rows = {r["file"]: r for r in physical["shards"]}
    objects, delta_bytes = [], {}
    for prior in original_manifest["objects"]:
        name = prior["file"]
        row = rows[name]
        auth = ledger["objects"][name]
        assert auth["publisher_sha256"] == prior["source_sha256"]
        assert auth["metadata_sha256"] == prior["metadata_sha256"]
        ranges = row["host_ranges"]
        gaps = additional(ranges, prior["ranges"])
        with (source / name).open("rb") as stream:
            digest, size = copy_ranges(stream.fileno(), gaps)
        extra = dict(ranges=gaps, host_sha256=digest, host_bytes=size)
        assert pack_path(cache, prior).stat().st_size == prior["host_bytes"]
        if not pack_path(cache, extra).is_file():
            capture(source / name, cache, dict(prior, **extra))
        variant = dict(
            ranges=ranges,
            host_sha256=auth["host"]["retained_sha256"],
            host_bytes=auth["host"]["retained_bytes"],
            placements=[qual["placement_sha256"]],
        )
        entry = dict(prior, extra=extra, variants=[variant])
        assert (
            sum(row[3] for row in slices_for(entry, variant)) == variant["host_bytes"]
        )
        delta_bytes[name] = size
        objects.append(entry)
    manifest = dict(
        checkpoint=physical["revision"],
        placement_sha256=qual["placement_sha256"],
        ledger_sha256=qual["range_ledger_sha256"],
        objects=objects,
    )
    assert sorted(delta_bytes) == sorted(qual["file_backed"])
    proof = exercise(manifest, physical, source, cache, cache / "reference")
    for name in delta_bytes:
        item = proof["host_proofs"][name]
        assert (
            item["retained_sha256"]
            == ledger["objects"][name]["host"]["retained_sha256"]
        )
        assert item["wire_bytes"] == 0
    save(loader / "host-pack-plan.json", manifest)
    save(loader / "file-home-check.json", proof)
    save(
        loader / "pack-qualification.json",
        dict(
            qualification_sha256=sha(loader / "qualification.json"),
            host_pack_plan_sha256=sha(loader / "host-pack-plan.json"),
            file_home_check_sha256=sha(loader / "file-home-check.json"),
            delta_bytes=delta_bytes,
            replayed_host_bytes=sum(
                ledger["objects"][n]["host"]["retained_bytes"] for n in delta_bytes
            ),
            scope="Linux CPU verification with real checkpoint files, a fresh private tmpfs and indexed native reads. No sponsored serving measurements.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("helpers", "bench", "original", "loader"):
        parser.add_argument(name, type=Path)
    qualify(**vars(parser.parse_args()))
