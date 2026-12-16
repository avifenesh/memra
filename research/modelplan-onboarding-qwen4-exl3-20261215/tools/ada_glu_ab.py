"""Qwen4 exact EXL3 gate/up fusion, original and paired launches on one stream."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from random import Random
import re
import statistics as st
import subprocess
import time

from ada_graph_admission import counters, elapsed, inputs, read, require, same_path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gates(out):
    lines = (out / "kernel.log").read_text().splitlines()
    require(sum(x.startswith("exl3-routed\tPASS\t6 cases") for x in lines) == 1, "host decoder")
    timings = {}
    for rates in ("7,7,8", "7,7,10", "8,8,10", "10,10,10"):
        for width in range(2, 10):
            prefix = f"rates={rates} width={width}"
            rows = [x for x in lines if x.startswith(prefix + " ")]
            require(len(rows) == 11 and rows[0] == prefix +
                    " activation=exact product=exact rows=exact reduced=exact guards=exact", prefix)
            samples = [[], []]
            for i, row in enumerate(rows[1:]):
                rep, on = 1+i//2, bool((i//2+i%2) % 2)
                m = re.fullmatch(fr"{prefix} rep={rep} fused={str(on).lower()} iterations=128 us=(\S+)", row)
                require(m and math.isfinite(float(m[1])) and float(m[1]) > 0, row)
                samples[on].append(float(m[1]))
            timings[prefix] = dict(original_us=st.median(samples[0]), fused_us=st.median(samples[1]),
                                   paired_gain_pct=100*st.median(a/b-1 for a, b in zip(*samples, strict=True)))
    parity = (out / "parity.log").read_text().splitlines()
    require(len(parity) == 9 and parity[-1] == "tether_parity: ALL PASS", "Tether oracle")
    for width, line in enumerate(parity[:-1], 1):
        m = re.fullmatch(fr"width={width} layers=5 worst_rel_to_max=(\S+) selector=\[(.+)\] PASS", line)
        require(m and 0 <= float(m[1]) <= 1e-5 and len(m[2].split(",")) == width, line)
    pattern = [(t, k) for t in range(2, 10) for k in range(1, t+1)] + [(2, 2)]
    require((out/"replay/pattern.csv").read_text().splitlines() == [f"{t},{k}" for t,k in pattern], "pattern")
    expected = [(r, t, k) for r, (t, k) in enumerate(pattern) for _ in range(k)]
    replays = {}
    for mode in (1, 0):
        for label in ("original", "fused"):
            path = out / "replay" / f"rewind-bit-replay-{label}-mt{mode}.tsv"
            text = path.read_text().splitlines()
            require(any(f"gdnmt={mode}" in s for s in text) and text[-1].endswith("pass=true"), str(path))
            require([s for s in text if s.startswith("# verify_glu_banks=")] ==
                    (["# verify_glu_banks=1800"] if label == "fused" else []), "real bank count")
            require([s for s in text if s[:1].isdigit()] ==
                    [f"{r}\t{t}\t{k}\t{i}\ttrue" for i,(r,t,k) in enumerate(expected)], "rewind")
            replays[path.name] = sha(path)
    return dict(bank=timings, replay=replays)


def plan(data, rep):
    short, history, _, _ = data
    for i, r in enumerate(short[:10] + history):
        yield dict(r, kind="warm", verify_glu=bool((i+rep) % 2), cutoff=.35)
    for panel in ((history, short[10:]) if rep % 2 else (short[10:], history)):
        for i, r in enumerate(panel):
            flip = int(r["name"].endswith("-1")) if r["kind"] == "speed" else i % 2
            first = bool((flip + rep) % 2)
            for on in (first, not first):
                yield dict(r, verify_glu=on, cutoff=.35)


def parse(raw, requests, data, arm):
    cfg, *rows = read(raw)
    short, historical, refs, traces = data
    tether = arm == "tether"
    depth = 4 if tether else 3
    require(cfg["depth"] == depth and cfg["chunk"] == 128 and cfg["exl3_trunk_bf16"] is True
            and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0" and cfg["tf32_override"] is None
            and cfg["drafter"] == ("tether-v4" if tether else "mtp")
            and cfg["mtp_loaded"] is (not tether) and cfg["mtp_defer"] is False
            and cfg["tokens_in_vocab"] == 248077 and cfg["draft_width"] == 248320
            and cfg["target_pool_bytes"]["used"] == (20291052168 if tether else 21014973064)
            and cfg["loaded_pool_bytes"]["used"] == (21078181128 if tether else 21014973064), "configuration")
    require(len(requests) == len(rows) == 84, "coverage")
    groups = defaultdict(dict)
    for req, row in zip(requests, rows, strict=True):
        name, s, on = req["name"], row["spec"], req["verify_glu"]
        require(all(row[k] == refs[name][k] for k in ("name", "prompt", "processed", "tokens", "stop"))
                and row["kind"] == req["kind"] and row["prompt"] == len(req["ids"])
                and row["capacity"] == row["prompt"] + req["limit"] + depth + 4, name)
        require(not s["adaptive"] and s["fixed_cost"] is None and math.isclose(s["cutoff"],.35,abs_tol=1e-6)
                and not any(s.get(k) for k in ("draft_graph","draft_graph_rounds","audit_graph","verify_conv_launches")),
                "unexpected probe policy")
        require(not tether or not s["zero_draft_rounds"], "empty Tether prefix")
        expected = 40 * (s["rounds"] - s["zero_draft_rounds"])
        require(s["verify_glu_banks"] == (expected if on else None), "dispatch count")
        if req["kind"] == "warm":
            continue
        require(expected > 0 and 0 < elapsed(row) <= row["wall_s"] and s["verify_ms"] > 0, "no bank work")
        counters(dict(row, spec=dict(s, draft_graph=False, draft_graph_rounds=0)),
                 depth, traces[name[:-1]] if tether and row["kind"] == "speed" else None)
        group = groups[row["kind"], on]
        require(name not in group, "duplicate")
        group[name] = row
    for kind, panel in (("speed", short[10:]), ("suite", historical)):
        x, y = groups[kind, False], groups[kind, True]
        require(x.keys() == y.keys() == {r["name"] for r in panel}, "unpaired requests")
        for name in x:
            same_path(x[name], y[name])
    return groups


def measure(group):
    rows = list(group.values())
    def total(key):
        return sum(r["spec"][key] for r in rows)
    n = total("rounds")
    return dict(decode=st.geometric_mean((r["processed"]-1)/elapsed(r) for r in rows),
                wall=st.geometric_mean(r["processed"]/r["wall_s"] for r in rows),
                first_ms=st.median(r["spec"]["first_token_ms"] for r in rows),
                rounds=n, accepted=total("accepted"), drafted=total("drafted"),
                processed=sum(r["processed"] for r in rows),
                verified_chunks=n-total("zero_draft_rounds"),
                bank_dispatches=sum(r["spec"]["verify_glu_banks"] or 0 for r in rows),
                peak_live_bytes=max(r["request_pool_bytes"]["peak_used"] for r in rows),
                **{k:total(k)/n for k in ("verify_ms", "chain_ms", "rewind_ms", "replay_ms")})


def compare(groups, intervals):
    result = {}
    for (arm, panel, on), left in groups.items():
        if on:
            continue
        right = groups[arm, panel, True]
        times = [[measure(g)["decode"] for g in v] for v in (left, right)]
        spread = [(max(v)-min(v))/st.median(v) for v in times]
        ratios = [b/a-1 for a,b in zip(*times, strict=True)]
        gain = st.median(ratios)
        cell = dict(n=len(ratios), spreads=spread, gains=ratios, median_gain=gain,
                    median_decode=list(map(st.median, times)),
                    escalate=max(spread)>.005 or abs(gain)<=2*math.hypot(*spread))
        result[f"{arm}:{panel}"] = cell
        if not intervals:
            continue
        for metric, fn in (("decode", elapsed), ("wall", lambda r:r["wall_s"]),
                           ("verify", lambda r:r["spec"]["verify_ms"])):
            clusters = defaultdict(list)
            for a, b in zip(left, right, strict=True):
                for name in a:
                    key = name.rsplit("-",1)[0] if panel == "speed" else (
                        name.split("_t")[0] if name.startswith("multiturn_") else name)
                    clusters[key].append(math.log(fn(a[name])/fn(b[name])))
            x = [st.mean(clusters[k]) for k in sorted(clusters)]
            n = len(x)
            require(n == (8 if panel == "speed" else 12), "cluster coverage")
            rng = Random(1216)
            draws = sorted(sum(rng.choices(x,k=n))/n for _ in range(20000))
            cell[metric+"_rate"] = dict(clusters=n, gain_pct=100*math.expm1(st.mean(x)),
                                      ci95_pct=[100*math.expm1(draws[j]) for j in (499,19499)])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "binary", "model", "tether", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--recheck", action="store_true")
    args = p.parse_args()
    require(__debug__, "trace oracles require assertions")
    data = inputs(args.root)
    results = dict(gates=gates(args.out), launches={})
    groups = defaultdict(list)
    needed = {"tether", "mtp"}
    last = 0
    for rep in range(5):
        for arm in (("mtp", "tether") if rep % 2 else ("tether", "mtp")):
            if arm not in needed:
                continue
            schedule = list(plan(data, rep))
            name = f"{rep}-{arm}"
            src, raw, log, timing = [args.out/f"{name}.{ext}" for ext in ("input.jsonl","jsonl","log","time.json")]
            if not args.recheck:
                cmd = [args.binary.resolve(), args.model, "4" if arm == "tether" else "3", "128"]
                if arm == "tether":
                    cmd += ["--tether", args.tether]
                with src.open("x") as f:
                    for r in schedule:
                        print(json.dumps(r), file=f)
                start = time.time_ns()
                with src.open("rb") as inp, raw.open("xb") as dst, log.open("xb") as err:
                    subprocess.run(cmd, stdin=inp, stdout=dst, stderr=err, timeout=600, check=True)
                with timing.open("x") as f:
                    json.dump(dict(command=list(map(str,cmd)), start_ns=start, end_ns=time.time_ns()), f)
            require(read(src) == schedule, "schedule")
            info = json.loads(timing.read_bytes())
            require(info["end_ns"] > info["start_ns"] > last, "launch ordering")
            last = info["end_ns"]
            results["launches"][name] = dict(start_ns=info["start_ns"], end_ns=last,
                sha256={f.name:sha(f) for f in (src,raw,log,timing)})
            for (kind, on), batch in parse(raw, schedule, data, arm).items():
                series = groups[arm,kind,on]
                if series:
                    for k, row in batch.items():
                        same_path(row, series[0][k])
                series.append(batch)
                print(rep, arm, kind, on, json.dumps(measure(batch)), flush=True)
        if rep == 2:
            results["first_three"] = compare(groups, False)
            needed = {k.split(":")[0] for k,r in results["first_three"].items() if r["escalate"]}
            if not needed:
                break
    results["verdict"] = compare(groups, True)
    results["runs"] = {f"{a}:{k}:{'fused' if on else 'original'}":[measure(g) for g in series]
                       for (a,k,on),series in groups.items()}
    path = args.out/"summary.json"
    if not args.recheck:
        with path.open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)
    require(results == json.loads(path.read_bytes()), "summary differs")


if __name__ == "__main__":
    main()
