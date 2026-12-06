"""Existing Memra fixed-capacity future-aware comparator and exhaustive small-instance check."""
from itertools import combinations, product


def min_reads(grants, capacity, warm=False):
    # Every host expert in this layer has the same physical size. A retained slot
    # should cover the earliest next use. Relax in-grant address protection and
    # allow a bypass on every miss. Warm start can preload *any* capacity experts.
    next_use = {}
    futures = [None] * len(grants)
    for step in reversed(range(len(grants))):
        futures[step] = {e: next_use.get(e, len(grants)) for e in grants[step]}
        next_use.update(dict.fromkeys(grants[step], step))
    cached = set(sorted(next_use, key=next_use.get)[:capacity]) if warm else set()
    misses = 0
    for step, ids in enumerate(grants):
        misses += len(ids - cached)
        next_use.update(futures[step])
        cached = set(sorted(cached | ids, key=lambda e: (next_use[e], e))[:capacity])
    return misses


def exhaustive(grants, cap, warm):
    universe = set().union(*grants)
    choices = lambda ids: (frozenset(subset) for k in range(min(len(ids), cap) + 1) for subset in combinations(ids, k))
    states = dict.fromkeys(choices(universe) if warm else [frozenset()], 0)
    for ids in grants:
        after = {}
        for prev, total in states.items():
            cost = total + len(ids - prev)
            for retained in choices(prev | ids):
                after[retained] = min(cost, after.get(retained, cost))
        states = after
    return min(states.values())


def self_check():
    cases = 0
    choices = [set(), {0}, {0, 1}, {1, 2}, {2}]
    for grants, cap, warm in product(product(choices, repeat=4), range(4), (False, True)):
        assert min_reads(grants, cap, warm) == exhaustive(grants, cap, warm)
        cases += 1
    return cases
