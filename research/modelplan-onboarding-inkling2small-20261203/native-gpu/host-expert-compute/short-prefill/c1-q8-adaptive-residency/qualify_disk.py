"""Materialize additional disk-backed experts from authenticated publisher byte ranges on Linux."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "extent-backing"
sys.path.insert(0, str(ORIGINAL))
from qualify_overlay import fetch_range, verify_source_ranges, write_at
from file_backing import pack_selected


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def save(p, v):
    temp = p.with_suffix(".pending")
    temp.write_text(json.dumps(v, indent=2) + "\n")
    temp.replace(p)


def main(root=HERE):
    disk = root / "disk"
    proof = read(disk / "disk-check.json")
    selection = read(disk / "disk-selection.json")
    signed = read(disk / "donor-inputs.json")
    old = read(ORIGINAL / "full-verification.json")
    assert (
        sha(disk / "donor-inputs.json") == proof["donor_inputs_sha256"]
        and sha(disk / "disk-selection.json") == proof["selection_sha256"]
    )
    assert (
        proof["checkpoint"]
        == selection["checkpoint"]
        == old["checkpoint"]
        == signed["checkpoint"]
    )
    checker = ORIGINAL / "native/target/release/inkling-disk-expert-check"
    assert (
        sha(checker)
        == proof["expected_native_checker_sha256"]
        == old["native_checker_sha256"]
    )
    geom = ORIGINAL / "expert-ranges.npz"
    assert sha(geom) == selection["geometry_sha256"]
    originals = ORIGINAL / "full-materialization"
    working = root / "materialized"
    working.mkdir(exist_ok=True)
    logs = working / "shards"
    logs.mkdir(exist_ok=True)
    with (working / "qualification.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        base = working / "base"
        if not base.exists():
            with tempfile.TemporaryDirectory(dir=working) as temp:
                clone = Path(temp) / "base"
                subprocess.run(
                    [
                        "cp",
                        "-a",
                        "--reflink=auto",
                        "--sparse=always",
                        str(originals / "base"),
                        str(clone),
                    ],
                    check=True,
                )
                for name, receipt in old["files"].items():
                    source = read(originals / "shards" / (name + ".json"))
                    assert source["payload_sha256"] == receipt["payload_sha256"]
                    with (clone / name).open("rb") as f:
                        assert (
                            verify_source_ranges(f.fileno(), source["spans"])
                            == receipt["payload_sha256"]
                        )
                clone.rename(base)

        def fetch(item):
            name, ranges = item
            signature = sha256(
                json.dumps(ranges, separators=(",", ":")).encode()
            ).hexdigest()
            log = logs / (name + ".json")
            spans = sorted((x, y) for r in ranges for x, y in r["parts"])
            assert all(b <= c for (a, b), (c, d) in zip(spans, spans[1:]))
            with (base / name).open("r+b", buffering=0) as dest:
                fd = dest.fileno()
                size = os.fstat(fd).st_size
                if log.exists():
                    cert = read(log)
                    if (
                        cert["input_sha256"] == signature
                        and verify_source_ranges(fd, spans) == cert["payload_sha256"]
                    ):
                        return cert
                for row in ranges:
                    a, b = row["lo"], row["hi"]
                    data = fetch_range(
                        signed["checkpoint"], name, size, a, b, row["sha256"]
                    )
                    for x, y in row["parts"]:
                        part = memoryview(data)[x - a : y - a]
                        assert len(part) == y - x
                        write_at(fd, x, part)
                        assert os.pread(fd, y - x, x) == part
                os.fsync(fd)
                cert = dict(
                    input_sha256=signature,
                    payload_sha256=verify_source_ranges(fd, spans),
                    payload_bytes=sum(b - a for a, b in spans),
                    wire_bytes=sum(r["hi"] - r["lo"] for r in ranges),
                    requests=len(ranges),
                )
                save(log, cert)
                print(name, cert["payload_bytes"], flush=True)
                return cert

        with ThreadPoolExecutor(max_workers=5) as workers:
            rows = list(workers.map(fetch, signed["objects"].items()))
        assert (
            sum(r["payload_bytes"] for r in rows) == proof["donor_bytes"]
            and sum(r["wire_bytes"] for r in rows) == proof["signed_source_bytes"]
        )
        chosen = selection["disk_backed_experts"]
        assert (
            len(chosen)
            == proof["file_overlay_experts"]
            == old["native_bound_experts"] + proof["extra_slots"]
        )
        entries = {}
        payload = selection["overlay_expert_payload_bytes"]
        with np.load(geom, allow_pickle=False) as g:
            files = g["files"].tolist()
            runs = g["runs"]
            headers = dict(zip(files, g["header_sha"].tolist(), strict=True))
            for pair in chosen:
                entry = []
                for f, a, b in runs[tuple(pair)]:
                    name = files[f]
                    a, b = int(a), int(b)
                    with (base / name).open("rb") as stream:
                        entry.append(
                            [
                                name,
                                a,
                                b - a,
                                verify_source_ranges(stream.fileno(), [(a, b)]),
                            ]
                        )
                entries[tuple(pair)] = {"ranges": entry}
        ids = working / "ids.txt"
        ids.write_text("".join(f"{i} {e}\n" for i, e in chosen))
        expected = f"{len(chosen)} {payload}"
        with tempfile.TemporaryDirectory(dir=working) as temp:
            overlay = Path(temp) / "overlay"
            overlay.mkdir()
            stats = pack_selected(base, overlay, entries, headers, payload)
            assert (
                subprocess.check_output(
                    [checker, base, overlay, ids], text=True
                ).strip()
                == expected
            )
            existing = set(
                map(tuple, read(ORIGINAL / "whole.json")["disk_backed_experts"])
            )
            donor = next(tuple(v) for v in chosen if tuple(v) not in existing)
            shard = overlay / "experts.safetensors"
            manifest = overlay / "memra-exl3-expert-overlay.json"
            seal = read(manifest)
            with shard.open("r+b", buffering=0) as stream:
                length = int.from_bytes(stream.read(8), "little")
                meta = json.loads(stream.read(length))
                prefix = f"model.llm.layers.{donor[0]}.mlp.experts.{donor[1]}."
                field = next(
                    v
                    for k, v in meta.items()
                    if k.startswith(prefix) and k.endswith(".trellis")
                )
                offset = 8 + length + field["data_offsets"][0]
                original = os.pread(stream.fileno(), 1, offset)
                assert len(original) == 1
                os.pwrite(stream.fileno(), bytes([original[0] ^ 1]), offset)
                seal["shards"][shard.name]["sha256"] = sha(shard)
                save(manifest, seal)
                damaged = subprocess.run(
                    [checker, base, overlay, ids], capture_output=True, text=True
                )
                assert (
                    damaged.returncode != 0 and "differs from base" in damaged.stderr
                ), damaged.stderr[:300]
                os.pwrite(stream.fileno(), original, offset)
                assert sha(shard) == stats["shard_sha256"]
                seal["shards"][shard.name]["sha256"] = stats["shard_sha256"]
                save(manifest, seal)
            assert (
                subprocess.check_output(
                    [checker, base, overlay, ids], text=True
                ).strip()
                == expected
            )
        result = dict(
            checkpoint=proof["checkpoint"],
            policy_sha256=proof["selection_sha256"],
            native_checker_sha256=sha(checker),
            native_bound_experts=len(chosen),
            all_twelve_planes_disk_backed=True,
            checked_weights_bytes=payload,
            control_experts_validated_against_original_receipt=old[
                "native_bound_experts"
            ],
            new_donors=proof["extra_slots"],
            donor_bytes=proof["donor_bytes"],
            signed_bytes=proof["signed_source_bytes"],
            rejected_resealed_donor_corruption=list(donor),
            source_sha256=proof["donor_inputs_sha256"],
            shards=dict(zip(signed["objects"], rows, strict=True)),
            **stats,
        )
        save(disk / "disk-qualified.json", result)
        print("Native bytes checked:", expected, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else HERE)
