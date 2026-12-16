"""Reconstruct every Tether K4 page/admission pair from the raw ID probe."""
from collections import defaultdict
from datetime import datetime, timezone
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import re
import statistics as st

from ada_ple_ab import check, decide, panel, read, require, schedule, summarize
from ada_tether_inspect import f32


def bootstrap(left, right):
    """Keep every repeated observation of the same prompt in the same block."""
    require(left.keys() == right.keys(), "missing pair")
    result = {}
    for metric in ("decode", "wall"):
        block = defaultdict(list)
        for rep, name in left:
            def duration(r):
                return r["wall_s"] - (r["spec"]["first_token_ms"] * .001 if metric == "decode" else 0)

            a, b = (duration(d[rep, name]) for d in (left, right))
            block[name.rsplit("-", 1)[0]].append(math.log(a / b))
        v = [st.mean(block[k]) for k in sorted(block)]
        require(len(v) == 8 and len({len(rows) for rows in block.values()}) == 1, "prompt balance")
        rng = Random(1216)
        draws = sorted(sum(rng.choices(v, k=8)) / 8 for _ in range(20000))
        result[metric] = dict(paired_gain_pct=100 * math.expm1(st.mean(v)),
                              ci95_pct=[100 * math.expm1(draws[j]) for j in (499, 19499)],
                              positive_prompts=sum(x > 0 for x in v))
    return result


def audit_q35(row, trace):
    s = row["spec"]
    pos = 1
    for (n, keep), (end, _) in zip(s["block_widths"], s["round_wall_ms"]):
        pred = trace[pos - 1]
        chance, depth = 1., n
        for j, p in enumerate(pred["q"][:n]):
            chance = f32(chance * f32(p))
            if chance < f32(.35):
                depth = max(j, 1)
                break
        require(depth == keep, "wrong confidence prefix")
        hits = 0
        while hits < keep and pred["path"][hits] == row["tokens"][pos + hits]:
            hits += 1
        require(end == pos + hits + 1, "unreproduced q35 boundary")
        pos = end


def samples(path):
    with path.open() as f:
        rows = csv.reader(f, skipinitialspace=True)
        require(next(rows)[0] == "timestamp", "telemetry header")
        raw = [(int(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f").replace(
            tzinfo=timezone.utc).timestamp() * 1e9), *map(float, r[1:])) for r in rows]
    gap = [(b[0] - a[0]) * 1e-6 for a, b in zip(raw, raw[1:])]
    require(min(gap) > 0 and max(gap) < 500 and 245 <= st.median(gap) <= 265, "telemetry interval")
    return raw


def audit(out, cases, plain, rates, q35, trace):
    require(__debug__, "checks require assertions")
    programs = {s[66:]: s[:64] for s in (out / "program.sha256").read_text().splitlines()}
    require(programs["bonus-ple-v2-89/qwen4exp_ids"] ==
            "7e8a46f2f28fb54821f5fe4b3ec8fd48fa42eb474f481020afb4152859498608", "binary")
    for name, path in zip(("warmed/speed.jsonl", "results-1/published/speed/speed-k0.jsonl",
                           "inspect-3/rates.jsonl", "admission-2/tether4.jsonl", "inspect-3/inspect.jsonl"),
                          (cases, plain, rates, q35, trace), strict=True):
        require(sha256(path.read_bytes()).hexdigest() == programs[name], name)
    cases, refs, baseline, traces = panel(cases, plain, rates, q35, trace)
    parity = (out / "parity.log").read_text().splitlines()
    require(parity[-1] == "tether_parity: ALL PASS" and len(parity) == 9, "drafter parity")
    for n, line in enumerate(parity[:-1], 1):
        m = re.fullmatch(fr"width={n} layers=5 worst_rel_to_max=(\S+) selector=\[(.+)\] PASS", line)
        require(m and 0 <= float(m[1]) <= 1e-5 and len(m[2].split(",")) == n, "drafter accuracy")
    thermal = samples(out / "gpu.csv")
    recorded = json.loads((out / "summary.json").read_bytes())
    escalation = json.loads((out / "escalation.json").read_bytes())
    count = 5 if any(r["reason"] for r in escalation.values()) else 3
    require(recorded["repetitions"] == count and len(list(out.glob("rep*.pages.jsonl"))) == 2*count,
            "escalation count")
    last = thermal[0][0] - 500_000_000
    groups, temperatures = defaultdict(dict), defaultdict(list)
    before = defaultdict(list)
    after, evicted, series = [], [], []
    requests = 0
    for rep in range(count):
        pair = {}
        for active in ([True, False] if rep % 2 else [False, True]):
            arm = "on" if active else "off"
            prefix = out / f"rep{rep}-{arm}"
            cfg, *rows = read(prefix.with_suffix(".jsonl"))
            meta, *frames = read(prefix.with_suffix(".pages.jsonl"))
            plan = schedule(cases, rep, active)
            require(cfg["depth"] == 4 and cfg["chunk"] == 128 and cfg["drafter"] == "tether-v4"
                    and not cfg["mtp_loaded"] and not cfg["mtp_defer"] and cfg["tf32_override"] is None
                    and cfg["tokens_in_vocab"] == 248077 and cfg["draft_width"] == 248320
                    and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0" and cfg["exl3_trunk_bf16"]
                    and cfg["target_pool_bytes"]["used"] == 20291052168
                    and cfg["loaded_pool_bytes"]["used"] == 21078181128, "arithmetic or residency")
            require(meta["start_ns"] > last and meta["relevant_pages"] == 10304
                    and 0 <= meta["resident_after_evict"] <= .01 * meta["relevant_pages"], "eviction or order")
            last = meta["start_ns"]
            evicted.append(meta["resident_after_evict"])
            for (phase, policy, case), row, frame, inp in zip(
                    plan, rows, frames, read(prefix.with_suffix(".input.jsonl")), strict=True):
                name = case["name"]
                require(inp == dict(case, ple_prefetch=active, cutoff=.35 if policy == "q35" else 0.,
                                     fixed_cost=4.5 if policy == "cost4.5" else None), "request order")
                require((phase, policy, active, name) == tuple(frame[k] for k in (
                    "phase", "policy", "prefetch", "name")), "timestamp join")
                require(last <= frame["start_ns"] < frame["end_ns"] and row["capacity"] == row["prompt"] + case["limit"] + 8,
                        "clock or capacity")
                last = frame["end_ns"]
                check(case, row, refs[name], baseline[name, policy], traces, policy, active)
                if policy == "q35":
                    audit_q35(row, traces[name[:-1]])
                requests += 1
                if phase == "warmup":
                    continue
                if phase in ("warm", "cold"):
                    pages = frame["pages"]
                    require(0 < pages <= meta["relevant_pages"] and 0 <= frame["resident_before"] <= pages
                            and .995 * pages <= frame["resident_after"] <= pages, "bonus page count")
                    x = frame["resident_before"] / pages
                    require(x >= .995 if phase == "warm" else x < .35, "priming")
                    before[phase].append(x)
                    after.append(frame["resident_after"] / pages)
                key = f"{arm}:{phase}/{policy}"
                require((rep, name) not in groups[key], "duplicate observation")
                groups[key][rep, name] = row
                sample = [s for s in thermal if frame["start_ns"] <= s[0] <= frame["end_ns"]]
                require(len(sample) >= 2, "missing thermal samples")
                temperatures[key].extend(sample)
            pair[arm] = summarize(prefix)
        series.append(pair)
    require(decide(series[:3]) == escalation and decide(series) == recorded["decision"]
            and series == recorded["arms"], "aggregate differs")
    report = dict(requests=requests, runs=count, samples=len(thermal), max_after_evict=max(evicted),
                  max_cold_before=max(before["cold"]), min_warm_before=min(before["warm"]),
                  min_after=min(after), arms={}, contrasts={})
    for key, group in groups.items():
        arm, label = key.split(":")
        observations = [x[arm][label] for x in series]
        median = {k: st.median(r[k] for r in observations) for k in observations[0]}
        temp = temperatures[key]
        report["arms"][key] = dict(**median, n=len(group), temperature_range_c=[
            min(s[1] for s in temp), max(s[1] for s in temp)], median_sm_mhz=st.median(s[3] for s in temp),
            peak_live_bytes=max(r["request_pool_bytes"]["peak_used"] for r in group.values()))
    for label, a, b in (("cold", "off:cold/fixed", "on:cold/fixed"),
                        ("primed", "off:warm/fixed", "on:warm/fixed"),
                        ("q35", "off:admission/fixed", "off:admission/q35"),
                        ("cost4.5", "off:admission/fixed", "off:admission/cost4.5"),
                        ("q35_vs_cost4.5", "off:admission/cost4.5", "off:admission/q35")):
        report["contrasts"][label] = bootstrap(groups[a], groups[b])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "cases", "plain", "rates", "q35", "trace"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
