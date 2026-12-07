"""Compare repeated C4 native grants using the same cache format and exact work counters."""

import json
from pathlib import Path
from statistics import mean, median, pstdev
import sys


WORK = (
    "expert_upload_bytes",
    "gathered_upload_bytes",
    "expert_upload_calls",
    "expert_cache_hits",
    "expert_cache_misses",
    "router_host_round_trips",
    "kernel_launches",
    "gathered_upload_waves",
    "copy_stream_waves",
)


def late_steps(burst):
    steps = burst["decode_profile"]
    opening = dict(steps[0]["positions"])
    assert len(opening) == 4 and len(set(opening.values())) == 4
    result = {}
    for step in steps:
        if len(step["positions"]) != 4:
            continue
        relative = {at - opening[slot] for slot, at in step["positions"]}
        if len(relative) == 1 and min(relative) >= 33:
            position = relative.pop()
            assert position not in result
            result[position] = step
    assert sorted(result) == list(range(33, 63)) and burst["full_width_continuation_steps"] == 30
    return result


def paired(first, second, work=WORK):
    a, b = late_steps(first), late_steps(second)
    paths = first["generated_ids"], second["generated_ids"]
    assert len(paths[0]) == 4 and paths[0].keys() == paths[1].keys()
    assert all(len(ids) == 64 for path in paths for ids in path.values())
    shared_tokens = min(
        next((i for i, (x, y) in enumerate(zip(paths[0][case], paths[1][case])) if x != y), 64)
        for case in paths[0]
    )
    rows = []
    for pos in a:
        before, after = a[pos], b[pos]
        one, two = before["counters"], after["counters"]
        fields = [k for k in work if k not in one or k not in two or one[k] != two[k]]
        rows.append(
            dict(
                output_token=pos + 2,
                same_slot_order=before["positions"] == after["positions"],
                differing_or_missing_counters=fields,
                roundtrip_saved_ms=before["roundtrip_ms"] - after["roundtrip_ms"],
                gather_prepare_saved_ms=(one["gathered_prepare_ns"] - two["gathered_prepare_ns"]) / 1e6,
            )
        )
    matched = [
        r
        for r in rows
        if r["output_token"] <= shared_tokens
        and r["same_slot_order"]
        and not r["differing_or_missing_counters"]
    ]
    result = dict(
        late_steps=len(rows),
        same_tokens=shared_tokens == 64,
        wholly_matched_prefix_tokens=shared_tokens,
        matched_native_work=len(matched),
        steps=rows,
    )
    if matched:
        wall = [r["roundtrip_saved_ms"] for r in matched]
        gather = [r["gather_prepare_saved_ms"] for r in matched]
        x, y = mean(wall), mean(gather)
        denom = pstdev(wall) * pstdev(gather)
        result["matched"] = dict(
            mean_roundtrip_saved_ms=x,
            mean_gather_prepare_saved_ms=y,
            median_roundtrip_saved_ms=median(wall),
            median_gather_prepare_saved_ms=median(gather),
            faster_native_steps=sum(v > 0 for v in wall),
            faster_gathers=sum(v > 0 for v in gather),
            pearson_r=mean((w - x) * (g - y) for w, g in zip(wall, gather)) / denom if denom else None,
        )
    return result


def report(receipt, http):
    assert receipt["concurrency"] == http["concurrency"] == 4 and receipt["prompt_tokens"] == 795
    assert receipt["package_sha256"] == http["package_sha256"] and receipt["checkpoint"] == http["checkpoint"]
    arms = {}
    for arm, profile in receipt["arms"].items():
        rounds = profile["rounds"]
        http_rows = http["rounds"][arm]
        assert (
            len(rounds) == len(http_rows) == 2
            and http_rows[0]["workload_sha256"] == http_rows[1]["workload_sha256"]
        )
        for run, row in zip(rounds, http_rows):
            assert all(run[k] == value for k, value in row["metrics"].items())
            assert run["late_expert_upload_bytes"] == row["native_late"]["totals"]["expert_upload_bytes"]
        entry = paired(*rounds)
        entry.update(
            http_result_sha256=[r["http_result_sha256"] for r in http_rows],
            workload_sha256=http_rows[0]["workload_sha256"],
        )
        arms[arm] = entry
    return dict(
        checkpoint=receipt["checkpoint"],
        package_sha256=receipt["package_sha256"],
        gpu=receipt["gpu"],
        concurrency=4,
        work_counters=WORK,
        arms=arms,
        scope="Differences are first timed burst minus second timed burst in the same arm. "
        "Adjacent grants reuse state. Correlations are descriptive.",
    )


if __name__ == "__main__":
    receipt, http, output = map(Path, sys.argv[1:])
    result = report(json.loads(receipt.read_bytes()), json.loads(http.read_bytes()))
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
