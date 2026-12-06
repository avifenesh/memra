"""Choose verified device extents that avoid the most measured publisher traffic within a byte budget."""

from bisect import bisect_right
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def subsets(rows, budget):
    totals = [(0, 0, ())]
    for name, cost, wire in rows:
        totals.extend(
            (used + cost, gain + wire, picked + (name,))
            for used, gain, picked in totals[:]
            if used + cost <= budget
        )
    return totals


def select(rows, budget):
    middle = len(rows) // 2
    right = []
    for used, gain, picked in sorted(
        subsets(rows[middle:], budget), key=lambda x: (x[0], -x[1], x[2])
    ):
        if not right or gain > right[-1][1]:
            right.append((used, gain, picked))
    costs = [r[0] for r in right]
    best = None
    for used, gain, picked in subsets(rows[:middle], budget):
        extra, avoided, more = right[bisect_right(costs, budget - used) - 1]
        candidate = (-gain - avoided, used + extra, picked + more)
        if best is None or candidate < best:
            best = candidate
    return best[2]


def make(root, traffic, budget):
    verified = read(root / "verified.json")
    physical = read(root / "control/placement.json")
    proof = read(root / "control/range-ledger.json")
    source = read(traffic)
    assert (
        source["placement_sha256"] == verified["original_placement_sha256"]
        and source["checkpoint"] == physical["revision"] == verified["checkpoint"]
        and source["policy_sha256"] == verified["policy_sha256"]
    )
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert (
        digest(root / "control/range-ledger.json")
        == verified["arms"]["control"]["range_ledger_sha256"]
    )
    assert read(root / "candidate/range-ledger.json")["objects"] == proof["objects"]
    assert physical["shards"] == read(root / "candidate/placement.json")["shards"]
    shards = {row["file"]: row for row in physical["shards"]}
    observed = source["phases"]["device"]["shards"]
    items = []
    for name, row in sorted(observed.items()):
        seal = proof["objects"][name]
        device = seal["device"]
        assert row["publisher_sha256"] == seal["publisher_sha256"] and not shards[
            name
        ].get("publisher")
        if row["transfer_mode"] == "whole":
            assert row["wire_bytes"] == seal["bytes"]
            assert row["retained_bytes"] == device["retained_bytes"] + sum(
                hi - lo for lo, hi in shards[name]["header_and_marker_ranges"]
            )
        else:
            assert row["transfer_mode"] == "ranges" and (
                row["retained_sha256"],
                row["retained_bytes"],
            ) == (device["retained_sha256"], device["retained_bytes"])
        assert device["retained_bytes"] == sum(
            hi - lo for lo, hi in shards[name]["device_ranges"]
        )
        items.append((name, device["retained_bytes"], row["wire_bytes"]))
    selected = select(items, budget)
    entries = []
    for name in selected:
        seal = proof["objects"][name]
        device = seal["device"]
        row = shards[name]
        trace = observed[name]
        entries.append(
            dict(
                file=name,
                source_sha256=seal["publisher_sha256"],
                source_bytes=seal["bytes"],
                device_sha256=device["retained_sha256"],
                device_bytes=device["retained_bytes"],
                ranges=row["device_ranges"],
                metadata_sha256=seal["metadata_sha256"],
                metadata_ranges=row["header_and_marker_ranges"],
                observed_wire_bytes=trace["wire_bytes"],
                original_mode=trace["transfer_mode"],
                retained_sha256=trace["retained_sha256"],
                retained_bytes=trace["retained_bytes"],
            )
        )
    return dict(
        checkpoint=verified["checkpoint"],
        policy_sha256=verified["policy_sha256"],
        source_receipt_sha256=digest(traffic),
        budget_bytes=budget,
        packed_bytes=sum(e["device_bytes"] for e in entries),
        observed_device_wire_bytes=sum(item[2] for item in items),
        avoidable_device_wire_bytes=sum(e["observed_wire_bytes"] for e in entries),
        objects=entries,
    )


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    out = make(here.parent, here / "transfer-source.json", 16 << 30)
    (here / "plan.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(
        {
            k: v
            for k, v in out.items()
            if k
            not in ("objects", "source_receipt_sha256", "policy_sha256", "checkpoint")
        },
        [s["file"] for s in out["objects"]],
    )
