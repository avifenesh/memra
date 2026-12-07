"""Recover physical CPU assignments for the synchronous Q8/Q8 transfer frontier."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-sharding"))
from frontier import native, ROW_BYTES, sha


def assign(products, need):
    # Preserve whole experts and all their ranks. Prefer the disk overlay on equal
    # gains. The same ordering is used across steps, independently of CPU timing.
    options = sorted(products, key=lambda p: (not p["overlay"], p["layer"], p["expert"]))
    count = sum(len(x["slots"]) for x in options)
    best = np.full(count+1, -1, dtype="i8")
    best[0] = 0
    keep = np.zeros((len(options), count+1), dtype=bool)
    for i, p in enumerate(options):
        uses = len(p["slots"])
        gain = p["bytes"] - ROW_BYTES*uses
        before = best[:-uses].copy()
        take = (before >= 0) & (before+gain > best[uses:])
        best[uses:][take] = before[take]+gain
        keep[i, uses:] = take
    valid = np.flatnonzero(best >= max(0, need))
    if not len(valid):
        return None
    budget = int(valid[0])
    selected = []
    for i in reversed(range(len(options))):
        if keep[i, budget]:
            item = options[i]
            selected.append(item)
            budget -= len(item["slots"])
    assert budget == 0
    selected.reverse()
    assert sum(p["bytes"]-ROW_BYTES*len(p["slots"]) for p in selected) == best[valid[0]]
    return selected


def main(short, repo, out):
    frontier = short / "c4-q8-sharding/frontier.json"
    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    overlay = short / "kv-c4-k8v5/extent-backing/whole.json"
    ref, backing = (json.loads(p.read_bytes()) for p in (frontier, overlay))
    assert ref["checkpoint"] == backing["checkpoint"] and ref["input_sha256"][fixture.name] == sha(fixture)
    backed = set(map(tuple, backing["disk_backed_experts"]))
    policy = ref["schedules"]["decayed"]
    with np.load(fixture, allow_pickle=False) as f:
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).reshape(-1, 63, 48, 32)
        i = f["names"].tolist().index("synchronous")
        sizes, caps = f["host_bytes"], f["slots"]
    states, sources = native(repo, ref["commits"]["decayed"], routes, sizes, caps, True)
    assert sources == policy["source_sha256"] and sha256(states.tobytes()).hexdigest() == policy["classified_routes_sha256"]
    rate = ref["rates_GB_s"]["registered_host_copy_replay"]
    bound = int(rate * 1e9 * 4/100)
    steps = []
    for step, expected in enumerate(policy["cases"]["synchronous"]["late_steps"], start=33):
        options = []
        for layer, picks in enumerate(routes[i, step]):
            bypass = states[i, step, layer] == 3
            for expert in np.unique(picks[bypass]):
                slots = np.flatnonzero(picks == expert)
                assert bypass[slots].all()
                options.append(dict(layer=layer, expert=int(expert), slots=slots.tolist(),
                                    bytes=int(sizes[layer, expert]), overlay=(layer, int(expert)) in backed))
        needed = expected["gpu_weight_bytes"]-bound
        picked = assign(options, needed)
        ranks = sum(len(x["slots"]) for x in picked) if picked is not None else None
        assert expected["position"] == step+1 and ranks == expected["minimum_cpu_products_for_100"]["registered_host_copy_replay"]
        if picked is None:
            continue
        saved = sum(x["bytes"]-ROW_BYTES*len(x["slots"]) for x in picked)
        by_layer = Counter(x["layer"] for x in picked)
        steps.append(dict(position=step+1, rank_products=ranks, distinct_experts=len(picked),
                          layers=len(by_layer), input_rows_to_download=sum(len({s//8 for x in picked
                              if x["layer"] == layer for s in x["slots"]}) for layer in by_layer),
                          gpu_weight_bytes=expected["gpu_weight_bytes"], saved_H2D_bytes=saved,
                          remaining_H2D_bytes=expected["gpu_weight_bytes"]-saved, experts=picked))
    assert len(steps) == 30
    ordered = sorted(steps, key=lambda s: (s["rank_products"], s["position"]))
    samples = {label: ordered[round(q*(len(ordered)-1))]["position"]
               for label, q in (("median", .5), ("upper_quartile", .75))}
    report = dict(checkpoint=ref["checkpoint"], commit=ref["commits"]["decayed"], cases=samples,
                  input_sha256={p.name: sha(p) for p in (frontier, fixture, overlay)}, registered_copy_GB_s=rate,
                  target_H2D_bytes_per_step=bound, steps=steps,
                  scope="Synchronous four-client frozen Q8 routes. Each application handles one entire "
                  "bypassed expert for one layer, returning a FP32 output per rank. The budget is for "
                  "40ms per grant. Every step is independently required to fit; results differ from an "
                  "average-rate budget. This ideal assignment uses complete current-step routing information.")
    out.write_text(json.dumps(report, indent=2) + "\n")
    for label, pos in samples.items():
        s = next(s for s in steps if s["position"] == pos)
        print(label, {k:v for k,v in s.items() if k != "experts"},
              "overlay", sum(x["overlay"] for x in s["experts"]))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
