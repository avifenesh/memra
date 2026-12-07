"""Recover the selected checkpoint fields from the authenticated publisher range ledger."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys


def main(short, bench, study):
    sys.path.insert(0, str(short / "kv-c4-k8v5/extent-backing"))
    from qualify_overlay import fetch_range, intersections, merge, read, restore_shard, save, verify_source_ranges, write_at

    lane = short / "c4-q8-cpu-shards"
    assignments = read(lane / "assignments.json")
    geometry = short / "c4-shard-backing/control"
    ledger = read(geometry / "range-ledger.json")
    placement = read(geometry / "placement.json")
    assert assignments["checkpoint"] == placement["revision"] == ledger["revision"]
    headers = bench / "kv-precision/extent-backing/headers"
    index = headers / "model.safetensors.index.json"
    assert hashlib.sha256(index.read_bytes()).hexdigest() == ledger["publisher_index_sha256"]
    weight_map = read(index)["weight_map"]
    selected = {s["position"] for s in assignments["steps"] if s["position"] in assignments["cases"].values()}
    requests = defaultdict(set)
    expected_bytes = {}
    for step in assignments["steps"]:
        if step["position"] in selected:
            for x in step["experts"]:
                prefix = f'model.llm.layers.{x["layer"]}.mlp.experts.{x["expert"]}.'
                expected_bytes[prefix] = x["bytes"]
                for part in ("w1", "w3", "w2"):
                    for tag in ("suh", "svh", "trellis", "mul1"):
                        key = prefix + part + "." + tag
                        requests[weight_map[key]].add(key)
    base, logs = study / "source", study / "proof"
    base.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    shapes = {r["file"]: r for r in placement["shards"]}
    packs = {r["file"]: r for arm in ("control", "candidate")
             for r in read(short / f"c4-shard-backing/{arm}/host-pack-plan.json")["objects"]}

    def recover(item):
        name, keys = item
        proof = ledger["objects"][name]
        metadata = (headers / (name+".metadata")).read_bytes()
        assert hashlib.sha256(metadata).hexdigest() == proof["metadata_sha256"]
        prefix = 8 + int.from_bytes(metadata[:8], "little")
        header = json.loads(metadata[8:prefix])
        spans = shapes[name]["header_and_marker_ranges"]
        path = base / name
        fields, wanted = {}, []
        with path.open("r+b" if path.exists() else "w+b", buffering=0) as stream:
            stream.truncate(proof["bytes"])
            offset = 0
            for lo, hi in spans:
                write_at(stream.fileno(), lo, metadata[offset:offset+hi-lo])
                offset += hi-lo
            assert offset == len(metadata)
        for key in sorted(keys):
            spec = header[key]
            lo, hi = (prefix + v for v in spec["data_offsets"])
            fields[key] = dict(file=name, offset=lo, bytes=hi-lo, shape=spec["shape"],
                               dtype={"I32":"<u4", "I16":"<i2", "F16":"<u2"}[spec["dtype"]])
            if key.endswith(".mul1"):
                assert any(a <= lo < hi <= b for a,b in spans)
            else:
                wanted.append((lo, hi))
        home = packs.get(name)
        store = bench / "verified-host-packs"
        requested = merge(wanted)
        def covers(ranges):
            return merge([(a,b) for lo,hi in ranges for a,b in intersections(lo,hi,requested)]) == requested
        if home and (not (store/(home["host_sha256"]+".pack")).is_file() or not covers(home["ranges"])):
            home = None
        if home or covers([(a,b) for a,b,_ in proof["host"]["ranges"]]):
            receipt = restore_shard(base, logs, assignments["checkpoint"], name, wanted, proof, home, store)
        else:
            # The Q8 cache can lend slots whose original backing was in the device wave.
            # Cover each requested byte once using the union of both signed-off range lists.
            remaining = requested
            wire = requests_sent = 0
            with path.open("r+b", buffering=0) as stream:
                for lo, hi, digest in sorted(proof["host"]["ranges"] + proof["device"]["ranges"],
                                              key=lambda span: span[1]-span[0]):
                    pieces = intersections(lo, hi, remaining)
                    if not pieces:
                        continue
                    data = fetch_range(assignments["checkpoint"], name, proof["bytes"], lo, hi, digest)
                    for a,b in pieces:
                        write_at(stream.fileno(), a, memoryview(data)[a-lo:b-lo])
                    remaining = [(a,b) for x,y in remaining for a,b in
                                 ((x,min(y,lo)), (max(x,hi),y)) if a<b]
                    wire += len(data)
                    requests_sent += 1
                    if not remaining:
                        break
                assert not remaining
                receipt = dict(file=name, spans=requested, payload_sha256=verify_source_ranges(stream.fileno(),requested),
                               selected_bytes=sum(b-a for a,b in requested), wire_bytes=wire, requests=requests_sent)
                save(logs / (name+".json"), receipt)
        with path.open("rb", buffering=0) as stream:
            for key, field in fields.items():
                raw = os.pread(stream.fileno(), field["bytes"], field["offset"])
                assert len(raw) == field["bytes"]
                if key.endswith(".mul1"):
                    assert int.from_bytes(raw, "little") == 0x83DCD12D
                field["sha256"] = hashlib.sha256(raw).hexdigest()
        print(name, len(fields), receipt["selected_bytes"], receipt["wire_bytes"], flush=True)
        return fields, receipt

    fields, receipts = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for group, receipt in pool.map(recover, sorted(requests.items())):
            fields.update(group)
            receipts[receipt["file"]] = receipt
    for prefix, expected in expected_bytes.items():
        group = [f for key, f in fields.items() if key.startswith(prefix) and not key.endswith(".mul1")]
        assert len(group) == 9 and sum(f["bytes"] for f in group) == expected
    save(lane / "fields.json", dict(revision=assignments["checkpoint"], fields=fields,
         distinct_experts=len(expected_bytes), payload_bytes=sum(expected_bytes.values()),
         assignments_sha256=hashlib.sha256((lane/"assignments.json").read_bytes()).hexdigest(),
         ledger_sha256=hashlib.sha256((geometry/"range-ledger.json").read_bytes()).hexdigest(), receipts=receipts))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
