"""Count cross-user expert overlap on archived Q8 routes for the four timed prompts."""

import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np


def counts(routes, host_bytes):
    hist = [0] * 5
    unique_per_layer = []
    host_occurrences = 0
    host_unique = 0
    all_upload = 0
    shared_upload = 0
    for step in routes:
        for layer, picks in enumerate(step):
            assert picks.shape == (4, 8) and all(len(set(row)) == 8 for row in picks)
            owners = np.bincount(picks.ravel(), minlength=384)
            assert len(owners) == 384 and owners.sum() == 32 and owners.max() <= 4
            unique_per_layer.append(int(np.count_nonzero(owners)))
            for n in range(1, 5):
                hist[n] += int(np.count_nonzero(owners == n))
            prices = host_bytes[layer]
            host_occurrences += int(owners[prices > 0].sum())
            host_unique += int(np.count_nonzero((prices > 0) & (owners > 0)))
            all_upload += int(np.dot(owners.astype(np.int64), prices.astype(np.int64)))
            shared_upload += int(prices[owners > 0].sum())
    denominator = 32 * len(unique_per_layer)
    assert denominator == sum(n * hist[n] for n in range(1, 5))
    return dict(grants=len(routes), distinct_experts_per_layer=mean(unique_per_layer),
                selections_per_layer=32, expert_layer_steps_by_number_of_users=hist[1:],
                fraction_selections_redundant_for_weight_lookup=1 - sum(hist)/denominator,
                fraction_selections_in_experts_used_by_multiple_users=1 - hist[1]/denominator,
                host_selections=host_occurrences, distinct_host_lookups=host_unique,
                unshared_host_weight_bytes=all_upload, shared_host_weight_bytes=shared_upload)


def main(fixture, receipt, output):
    parent = json.loads(receipt.read_bytes())
    with np.load(fixture, allow_pickle=False) as data:
        names = data["names"].tolist()
        rows = data["rows"][data["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u4")
        sizes = data["host_bytes"]
    assert rows.shape == (33, 63, 48, 4, 8) and len(set(names)) == len(names)
    assert sizes.shape == (48, 384) and np.count_nonzero(sizes == 0) == 6614
    windows = {}
    for name, routes in zip(names, rows, strict=True):
        assert hashlib.sha256(routes.tobytes()).hexdigest() == parent["offsets"][name]["selected_sha256"]
        windows[name] = counts(routes[33:], sizes)
    sync = rows[names.index("synchronous")]
    spread = [w["distinct_experts_per_layer"] for w in windows.values()]
    result = dict(checkpoint=parent["checkpoint"], cohort=parent["cohort"],
                  route_file_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                  parent_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
                  synchronous_first_11=counts(sync[:11], sizes), synchronous_late=windows["synchronous"],
                  overlapping_windows_late_distinct_min_median_max=[min(spread), median(spread), max(spread)],
                  windows=windows,
                  scope="Q8/Q8 archived per-user routes combined at equal decode positions or specified offsets. "
                        "Counts model within-step weight reuse. Physical transfer also depends on cache state.")
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
