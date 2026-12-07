"""Replay a byte-bounded host cache of packed retained experts on verified C4 routes."""

from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-sharding"))
from frontier import native, sha


class PackedCache:
    def __init__(self, limit):
        self.limit = limit
        self.resident = OrderedDict()
        self.used = 0

    def access(self, key, size):
        if key in self.resident:
            assert self.resident[key] == size
            self.resident.move_to_end(key)
            return size
        if size <= self.limit:
            while self.used + size > self.limit:
                _, retired = self.resident.popitem(last=False)
                self.used -= retired
            self.resident[key] = size
            self.used += size
        return 0


def fills_by_step(routes, states, prices):
    steps = []
    for picks, classes in zip(routes, states, strict=True):
        fills = []
        for layer, (ids, state) in enumerate(zip(picks, classes, strict=True)):
            # Each retained expert is packed once per layer even when several users select it.
            for expert in dict.fromkeys(ids[state == 2].tolist()):
                size = int(prices[layer, expert])
                assert size > 0
                fills.append(((layer, expert), size))
        steps.append(fills)
    return steps


def check_cache():
    cache = PackedCache(7)
    assert [cache.access(k, s) for k, s in [(0, 3), (1, 3), (0, 3), (2, 4), (0, 3), (1, 3), (3, 8)]] == [0, 0, 3, 0, 3, 0, 0]
    assert list(cache.resident) == [0, 1] and cache.used == 6
    empty = PackedCache(0)
    assert empty.access(0, 3) == empty.access(0, 3) == empty.used == 0


def analyze(repo, short, output):
    check_cache()
    reference_path = short / "c4-q8-sharding/frontier.json"
    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    reference = json.loads(reference_path.read_bytes())
    assert sha(fixture) == reference["input_sha256"][fixture.name]
    with np.load(fixture, allow_pickle=False) as f:
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).reshape(-1, 63, 48, 32)
        prices, caps, names = f["host_bytes"], f["slots"], f["names"].tolist()
    assert routes.shape == (33, 63, 48, 32)
    reference_stock = reference["schedules"]["stock"]
    states, sources = native(repo, reference["commits"]["stock"], routes, prices, caps, False)
    assert sources == reference_stock["source_sha256"]
    assert sha256(states.tobytes()).hexdigest() == reference_stock["classified_routes_sha256"]

    budgets = (0, 128, 512, 2048, 4096, 8192)
    cases = {}
    for i, name in enumerate(names):
        steps = fills_by_step(routes[i], states[i], prices)
        late = [sum(size for _, size in fills) for fills in steps[33:]]
        assert late == [r["retained_fill_bytes"] for r in reference_stock["cases"][name]["late_steps"]]
        hits_by_budget = {}
        for mib in budgets:
            cache = PackedCache(mib * 1024**2)
            hits = []
            for fills in steps:
                hits.append(sum(cache.access(key, size) for key, size in fills))
            assert cache.used <= cache.limit and all(h <= n for h, n in zip(hits[33:], late, strict=True))
            hits_by_budget[mib] = sum(hits[33:])
        cases[name] = dict(late_retained_bytes=sum(late), late_pack_bytes_avoided=hits_by_budget)
    summary = {}
    for mib in budgets:
        fractions = [case["late_pack_bytes_avoided"][mib] / case["late_retained_bytes"] for case in cases.values()]
        summary[mib] = dict(median_fraction=float(np.median(fractions)),
                            min_fraction=min(fractions), max_fraction=max(fractions),
                            synchronous_bytes_per_step=cases["synchronous"]["late_pack_bytes_avoided"][mib] / 30)
    report = dict(checkpoint=reference["checkpoint"], fixture_sha256=sha(fixture), reference_sha256=sha(reference_path),
                  classified_routes_sha256=reference_stock["classified_routes_sha256"], method_sha256=sha(Path(__file__)),
                  warm_steps=33, measured_steps=30, cases=cases, summary=summary,
                  scope="Counterfactual host-side LRU of immutable packed retained fills. Each case starts empty. "
                        "Within each layer access is in first-selected route order. Byte limits exclude allocator "
                        "padding and in-flight DMA references. Reuse removes CPU repacking only. GPU uploads and "
                        "the device cache stay identical. Cases include correlated offsets of four prompts.")
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    repo, short, output = map(Path, sys.argv[1:])
    analyze(repo, short, output)
