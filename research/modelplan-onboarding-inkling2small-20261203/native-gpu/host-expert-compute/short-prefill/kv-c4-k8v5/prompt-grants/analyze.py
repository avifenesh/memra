"""Price real prompt schedules and check selected grants with Memra's bank planner."""

import argparse
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Traffic:
    def __init__(self, routes, costs):
        self.routes = routes
        self.costs = costs
        self.prefix = []
        layers = np.arange(costs.shape[0])[:, None]
        for route in routes:
            counts = np.zeros((len(route) + 1, *costs.shape), dtype=np.uint16)
            for row, experts in enumerate(route, 1):
                counts[row, layers, experts] = 1
            np.cumsum(counts, axis=0, out=counts)
            self.prefix.append(counts)

    @lru_cache(maxsize=4096)
    def bytes(self, spans):
        touched = np.zeros_like(self.costs, dtype=bool)
        for slot, start, count in spans:
            end = start + count
            assert count > 0 and 0 <= start < end <= len(self.routes[slot])
            np.logical_or(
                touched, self.prefix[slot][end] != self.prefix[slot][start], out=touched
            )
        return int(self.costs.sum(where=touched, dtype=np.uint64))

    def schedule(self, row):
        after = [0] * len(self.routes)
        until_first_token = [None] * len(after)
        traffic = []
        for grant in row["grants"]:
            assert sum(s[2] for s in grant) <= row["width"]
            traffic.append(self.bytes(tuple(tuple(s) for s in grant)))
            for slot, start, count in grant:
                assert after[slot] == start and until_first_token[slot] is None
                after[slot] += count
                if after[slot] == len(self.routes[slot]):
                    until_first_token[slot] = sum(traffic)
        assert after == [len(p) for p in self.routes] and all(
            n is not None for n in until_first_token
        )
        return dict(
            width=row["width"],
            mode=row["mode"],
            grants=row["grants"],
            grant_bytes=traffic,
            bytes_at_first_token=until_first_token,
            earliest_bytes=min(until_first_token),
            median_bytes=int(median(until_first_token)),
            total_bytes=sum(traffic),
        )

    def native_price(self, work, spans, stage):
        rows = np.concatenate([self.routes[i][p : p + n] for i, p, n in spans])
        np.arange(rows.shape[0] * rows.shape[2], dtype="<u4").tofile(work / "selected")
        total_bytes = waves = 0
        for layer, costs in enumerate(self.costs):
            rows[:, layer].astype("<u4").tofile(work / "ids")
            costs.astype("<u4").tofile(work / "sizes")
            output = subprocess.check_output(
                [
                    work / "waves",
                    work / "ids",
                    work / "selected",
                    work / "sizes",
                    str(stage),
                ],
                text=True,
            )
            planned = [list(map(int, line.split())) for line in output.splitlines()[1:]]
            uploaded = [e for wave in planned for e in wave]
            expected = np.intersect1d(rows[:, layer], np.flatnonzero(costs)).tolist()
            assert sorted(uploaded) == expected
            total_bytes += int(costs[uploaded].sum(dtype=np.uint64))
            waves += len(planned)
        assert total_bytes == self.bytes(tuple(tuple(s) for s in spans))
        return dict(bytes=total_bytes, waves=waves)


def analyze(folder, native, output):
    data = json.loads(gzip.decompress((folder / "schedules.json.gz").read_bytes()))
    source = data["source_sha256"]
    assert digest(native) == source["expert_waves.rs"]
    assert digest(folder / "c8-affinity.json") == source["c8_affinity"]
    for name in ("prompt-routes.txt", "host-bytes-77.txt", "host-bytes-333.txt"):
        assert digest(folder / name) == source[name]
    values = np.loadtxt(folder / "prompt-routes.txt", dtype="<u2").reshape(-1, 48, 8)
    assert len(values) == sum(data["lengths"]) and values.max() < 384
    routes = np.split(values, np.cumsum(data["lengths"])[:-1])
    short = [routes[i] for i in data["c4_slots"]]
    assert (
        hashlib.sha256(np.concatenate(short).astype("<u4").tobytes()).hexdigest()
        == data["prompt_sha256"]
    )
    four = Traffic(short, np.loadtxt(folder / "host-bytes-77.txt", dtype="<u4"))
    eight = Traffic(routes, np.loadtxt(folder / "host-bytes-333.txt", dtype="<u4"))
    prices = [four.schedule(r) for r in data["schedules"]]
    base = prices[-1]
    assert base["width"] == 1024 and base["grant_bytes"] == [data["c4_joint_bytes"]]
    assert all(p["total_bytes"] >= base["total_bytes"] for p in prices)
    candidates = [p for p in prices if p["median_bytes"] < base["median_bytes"]]
    # Distinct trade-offs in median first-token traffic and total transferred weights.
    frontier = []
    for row in sorted(
        prices,
        key=lambda p: (p["total_bytes"], p["median_bytes"], p["width"], p["mode"]),
    ):
        if not frontier or row["median_bytes"] < frontier[-1]["median_bytes"]:
            frontier.append(row)
    selected = {"joint": base}
    if candidates:
        selected["smallest_total_with_lower_median"] = min(
            candidates, key=lambda p: (p["total_bytes"], p["median_bytes"])
        )
        selected["smallest_median"] = min(
            candidates, key=lambda p: (p["median_bytes"], p["total_bytes"])
        )
    selected["earliest_first_token"] = min(
        prices, key=lambda p: (p["earliest_bytes"], p["total_bytes"])
    )
    sponsor = json.loads((folder / "c8-affinity.json").read_bytes())
    assert sponsor["heads"]["exact"] == sponsor["heads"]["rows"] == 32
    assert all(row["matched_ids"] for row in sponsor["rounds"])
    cases = data["cases"]
    c8 = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copyfile(native, work / "expert_waves.rs")
        shutil.copyfile(folder / "prompt_waves.rs", work / "main.rs")
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "-O",
                "-Awarnings",
                work / "main.rs",
                "-o",
                work / "waves",
            ],
            check=True,
        )
        for width in (2304, 3023):
            rounds = [
                r
                for r in sponsor["rounds"]
                if r["width"] == width and r["arm"] != "warm"
            ]
            assert len(rounds) == 4
            plans = []
            for grant, actual in zip(
                rounds[0]["spans"], rounds[0]["gather"], strict=True
            ):
                spans = [(cases.index(name), p, n) for name, p, n in grant]
                ref = eight.native_price(work, spans, data["stage"])
                plans.append(
                    dict(
                        **ref,
                        rtx_expert_bytes=actual["expert_upload_bytes"],
                        rtx_gathered_bytes=actual["gathered_upload_bytes"],
                        rtx_waves=actual["gathered_upload_waves"],
                    )
                )
            assert all(r["spans"] == rounds[0]["spans"] for r in rounds)
            assert all(
                [
                    (
                        g["expert_upload_bytes"],
                        g["gathered_upload_bytes"],
                        g["gathered_upload_waves"],
                    )
                    for g in r["gather"]
                ]
                == [
                    (p["rtx_expert_bytes"], p["rtx_gathered_bytes"], p["rtx_waves"])
                    for p in plans
                ]
                for r in rounds
            )
            c8[str(width)] = dict(
                grants=plans,
                all_bytes_equal=all(
                    p["bytes"] == p["rtx_expert_bytes"] == p["rtx_gathered_bytes"]
                    for p in plans
                ),
                all_wave_counts_equal=all(p["waves"] == p["rtx_waves"] for p in plans),
            )
        for row in selected.values():
            row["native"] = [
                four.native_price(work, grant, data["stage"]) for grant in row["grants"]
            ]
    result = dict(
        checkpoint=data["checkpoint"],
        cohort=[cases[i] for i in data["c4_slots"]],
        prompt_tokens=[len(r) for r in short],
        source_sha256=source,
        schedules_checked=len(prices),
        hardware_crosscheck=c8,
        selected=selected,
        median_total_frontier=frontier,
        scope="Frozen Q8 router decisions, actual Layby scheduler spans, fixed 77-donor C4 placement. Bytes at first token measure cumulative expert uploads until that prompt's last grant. Latency and K8/V5 routes require the RTX trial.",
    )
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "native", "output"):
        parser.add_argument(name, type=Path)
    analyze(**vars(parser.parse_args()))
