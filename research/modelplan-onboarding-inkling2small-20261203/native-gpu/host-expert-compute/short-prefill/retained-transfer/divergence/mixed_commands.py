"""Partition immutable EXL3 source spans into compact staging and direct DMA destinations."""

from bisect import bisect_right


def contains(ranges, interval):
    start, end = interval
    pos = bisect_right(ranges, [start, float("inf")]) - 1
    return pos >= 0 and ranges[pos][1] >= end


def commands(ranges, regions, full_wave=False):
    tagged = [
        (file, start, size, contains(regions.get(file, []), (start, start + size)))
        for file, start, size in ranges
    ]
    direct_allowed = not full_wave or all(t[3] for t in tagged)
    staged, transfers = [], []
    scratch = destination = 0
    for file, start, size, direct in tagged:
        if direct and direct_allowed:
            origin, position = file, start
        else:
            staged.append((file, start, size))
            origin, position = None, scratch
            scratch += size
        if (
            transfers
            and transfers[-1][0] == origin
            and transfers[-1][1] + transfers[-1][3] == position
        ):
            transfers[-1][3] += size
        else:
            transfers.append([origin, position, destination, size])
        destination += size
    assert sum(n for _, _, _, n in transfers) == destination
    assert all(a[2] + a[3] == b[2] for a, b in zip(transfers, transfers[1:]))
    assert sum(n for f, _, _, n in transfers if f is None) == scratch
    return staged, transfers
