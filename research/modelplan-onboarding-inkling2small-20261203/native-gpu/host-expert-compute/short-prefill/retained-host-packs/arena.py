"""Allocate page-aligned host pack slots by the checkpoint's eligible expert sizes."""

from collections import Counter, OrderedDict
from time import perf_counter_ns

from bench_packs import paged


def capacity(sizes, budget):
    counts = Counter(size for size in sizes if size)
    charge = {size: (size + 4095) & ~4095 for size in counts}
    total = sum(n * charge[size] for size, n in counts.items())
    slots = {size: budget * n // total for size, n in counts.items()}
    left = budget - sum(charge[size] * n for size, n in slots.items())
    for size in sorted(slots, key=lambda s: (-(budget * counts[s] % total), s)):
        if charge[size] <= left:
            slots[size] += 1
            left -= charge[size]
    assert min(slots.values()) > 0 and 0 <= left < min(charge.values())
    return charge, slots


def expected_hits(case, sizes, slots):
    # Independent list-based recency calculation. Observe accesses in grant order.
    queues = {size: [] for size in slots}
    seen = set()
    reused = 0
    for i, groups in enumerate(case["grants"]):
        for group in groups:
            for key in group:
                size = sizes[key]
                ids = queues[size]
                if key in ids:
                    if i >= 33:
                        reused += size
                    ids.remove(key)
                    ids.append(key)
                elif key in seen:
                    if len(ids) == slots[size]:
                        del ids[0]
                    ids.append(key)
                seen.add(key)
    return reused


class HostArena:
    def __init__(self, case, sizes, budget):
        charges, slots = capacity(sizes, budget)
        self.expected_late = expected_hits(case, sizes, slots)
        self.live = {size: OrderedDict() for size in slots}
        self.charge, self.slots = charges, slots
        start = perf_counter_ns()
        self.banks = {size: paged(charges[size] * count) for size, count in slots.items()}
        for bank in self.banks.values():
            bank.fill(0)
        self.setup_ms = (perf_counter_ns() - start) / 1e6
        self.bytes = sum(map(len, self.banks.values()))
        assert self.bytes <= budget

    def touch(self, key, size):
        self.live[size].move_to_end(key)

    def acquire(self, key, size):
        live = self.live[size]
        assert key not in live
        evicted, index = live.popitem(last=False) if len(live) == self.slots[size] else (None, len(live))
        live[key] = index
        start = index * self.charge[size]
        return evicted, self.banks[size][start:start + size]
