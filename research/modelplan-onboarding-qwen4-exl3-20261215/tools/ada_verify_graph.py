"""Time request-local graph execution of exact EXL3 verification on Ada."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import re
import statistics as st
import subprocess
import time

from ada_graph_admission import counters, elapsed, inputs, read, require, same_path


SEGMENTS = [[0, 1], [2, 3]] + [[i, i+3] for i in range(4, 40, 4)]
PATTERN = ([(t, 1) for t in range(2, 10)] + [(t, t) for t in range(9, 1, -1)] +
           [(t, keep) for t in range(2, 10) for keep in range(1, t+1)] + [(2, 2)])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def census(stats, multi, *, widths=None):
    """One eager occurrence, then exactly one capture per segment for a width."""
    require(stats["segments"] == SEGMENTS and stats["gdnmt"] is multi, "position-dependent graph")
    counts = Counter()
    for row in stats["widths"]:
        t, n = row["width"], row["chunks"]
        require(type(t) is int and 2 <= t <= 9 and t not in counts and n > 0, "width")
        counts[t] = n
        require(row["captures"] == len(SEGMENTS)*int(n > 1)
                and row["launches"] == (n-1)*len(SEGMENTS), "capture or replay count")
        if n == 1:
            require(row["kernels"] == row["device_copies"] == row["build_us"] == 0, "cold graph")
        else:
            # Two rewind inputs, the history roll and, on the per-token
            # path, T-1 prefix copies. Other operations may also use D2D.
            copies = 2 + (3 if t == 2 else 1) + (0 if multi else t-1)
            require(row["kernels"] >= 29*11 and row["device_copies"] >= 29*copies
                    and row["build_us"] > 0, "missing kernels or snapshots")
    if widths is not None:
        require(counts == Counter(widths), "wrong graph widths")
    return counts


def gates(out):
    parity = (out/"parity.log").read_text().splitlines()
    require(len(parity) == 9 and parity[-1] == "tether_parity: ALL PASS", "selector parity")
    for t, line in enumerate(parity[:-1], 1):
        m = re.fullmatch(fr"width={t} layers=5 worst_rel_to_max=(\S+) selector=\[(.+)\] PASS", line)
        require(m and 0 <= float(m[1]) <= 1e-5 and len(m[2].split(",")) == t, line)
    base = out/"replay"
    require((base/"pattern.csv").read_text().splitlines() == [f"{t},{k}" for t,k in PATTERN], "pattern")
    rows = [(r, t, k) for r, (t, k) in enumerate(PATTERN) for _ in range(k)]
    require(len(PATTERN) == 61 and len(rows) == 218, "replay coverage")
    expected = [f"{r}\t{t}\t{k}\t{i}\ttrue" for i,(r,t,k) in enumerate(rows)]
    checks = {}
    for mt in (1, 0):
        for mode in ("eager", "graph"):
            f = base / f"rewind-bit-replay-{mode}-mt{mt}.tsv"
            lines = f.read_text().splitlines()
            require(any(f"gdnmt={mt}" in s for s in lines)
                    and lines[-1].endswith("pass=true")
                    and [s for s in lines if s[:1].isdigit()] == expected, f.name)
            info = [json.loads(s.split("=",1)[1]) for s in lines if s.startswith("# verify_graph=")]
            require(len(info) == int(mode == "graph"), "graph instrumentation")
            if info:
                census(info[0], bool(mt), widths=[t for t,_ in PATTERN])
            checks[f.name] = dict(sha256=digest(f), stats=info)
    return checks


def plan(data, rep):
    short, history, _, _ = data
    for i, row in enumerate(short[:10]+history):
        yield dict(row, kind="warm", cutoff=.35, verify_graph=bool((i+rep)%2))
    for panel in ((history, short[10:]) if rep%2 else (short[10:], history)):
        for i, row in enumerate(panel):
            flip = int(row["name"].endswith("-1")) if row["kind"] == "speed" else i%2
            first = bool((flip+rep)%2)
            for active in (first, not first):
                yield dict(row, cutoff=.35, verify_graph=active)


def parse(path, requests, data, arm):
    short, history, refs, traces = data
    cfg, *rows = read(path)
    tether = arm == "tether"
    depth = 4 if tether else 3
    require(cfg["kind"] == "config" and cfg["depth"] == depth and cfg["chunk"] == 128
            and cfg["exl3_trunk_bf16"] and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0"
            and cfg["tf32_override"] is None and cfg["mtp_loaded"] is (not tether)
            and not cfg["mtp_defer"] and cfg["drafter"] == ("tether-v4" if tether else "mtp")
            and cfg["draft_width"] == 248320 and cfg["tokens_in_vocab"] == 248077
            and cfg["target_pool_bytes"]["used"] == (20291052168 if tether else 21014973064)
            and cfg["loaded_pool_bytes"]["used"] == (21078181128 if tether else 21014973064), "configuration")
    require(len(rows) == len(requests) == 84, "request coverage")
    groups = defaultdict(dict)
    for req, row in zip(requests, rows, strict=True):
        name, s, active = req["name"], row["spec"], req["verify_graph"]
        require(all(row[k] == refs[name][k] for k in ("prompt","name","tokens","stop","processed"))
                and row["kind"] == req["kind"] and row["prompt"] == len(req["ids"])
                and row["capacity"] == row["prompt"]+req["limit"]+depth+4, name)
        require(not s["adaptive"] and s["fixed_cost"] is None and math.isclose(s["cutoff"],.35,abs_tol=1e-6)
                and (s["verify_graph"] is not None) == active
                and not any(s.get(k) for k in ("draft_graph", "draft_graph_rounds", "verify_glu_banks",
                                               "verify_conv_launches")), "policy")
        if active:
            counts = census(s["verify_graph"], True, widths=(
                [k+1 for _,k in s["block_widths"]] if tether else None))
            require(max(counts, default=0) <= depth+1
                    and sum(counts.values()) == s["rounds"]-s["zero_draft_rounds"]
                    and sum((k-1)*n for k,n in counts.items()) == s["drafted"], "actual verify widths")
        if req["kind"] == "warm":
            continue
        require(not active or max(counts.values(), default=0) > 2, "no graph reuse")
        require(0 < elapsed(row) <= row["wall_s"] and s["verify_ms"] > 0, "timing")
        counters(dict(row, spec=dict(s, draft_graph=False, draft_graph_rounds=0)), depth,
                 traces[name[:-1]] if tether and req["kind"] == "speed" else None)
        batch = groups[req["kind"], active]
        require(name not in batch, "duplicate")
        batch[name] = row
    for panel, expected in (("speed", short[10:]), ("suite", history)):
        left, right = groups[panel,False], groups[panel,True]
        require(left.keys() == right.keys() == {r["name"] for r in expected}, "incomplete pairs")
        for k in left:
            same_path(left[k], right[k])
    return groups


def measure(group):
    rows = list(group.values())
    def total(key):
        return sum(r["spec"][key] for r in rows)
    tables = [w for r in rows for w in (r["spec"]["verify_graph"] or {}).get("widths", [])]
    n = total("rounds")
    return dict(decode=st.geometric_mean((r["processed"]-1)/elapsed(r) for r in rows),
                wall=st.geometric_mean(r["processed"]/r["wall_s"] for r in rows),
                first_ms=st.median(r["spec"]["first_token_ms"] for r in rows),
                processed=sum(r["processed"] for r in rows),
                rounds=n, drafted=total("drafted"), accepted=total("accepted"),
                verify_ms=total("verify_ms")/n, chain_ms=total("chain_ms")/n,
                rewind_ms=total("rewind_ms")/n, replay_ms=total("replay_ms")/n,
                peak_live_bytes=max(r["request_pool_bytes"]["peak_used"] for r in rows),
                min_free_bytes=min(r["free_bytes"] for r in rows),
                **{k:sum(w[k] for w in tables) for k in ("captures", "launches", "build_us")})


def compare(groups, intervals):
    result = {}
    for (arm, panel, active), a in groups.items():
        if active:
            continue
        b = groups[arm,panel,True]
        times = [[measure(g)["decode"] for g in series] for series in (a, b)]
        spreads = [(max(v)-min(v))/st.median(v) for v in times]
        gains = [y/x-1 for x,y in zip(*times, strict=True)]
        effect = st.median(gains)
        cell = dict(n=len(gains), gains=gains, median_gain=effect, median_decode=list(map(st.median, times)),
                    spreads=spreads, escalate=max(spreads)>.005 or abs(effect)<=2*math.hypot(*spreads))
        result[f"{arm}:{panel}"] = cell
        if not intervals:
            continue
        for key, fn in (("decode", elapsed), ("wall", lambda r:r["wall_s"]),
                        ("verify", lambda r:r["spec"]["verify_ms"])):
            by_prompt = defaultdict(list)
            for left,right in zip(a,b,strict=True):
                for name in left:
                    root = name.rsplit("-",1)[0] if panel=="speed" else (
                        name.split("_t",1)[0] if name.startswith("multiturn_") else name)
                    by_prompt[root].append(math.log(fn(left[name])/fn(right[name])))
            x = [st.mean(by_prompt[k]) for k in sorted(by_prompt)]
            n = len(x)
            require(n == (8 if panel=="speed" else 12), "prompt balance")
            rng = Random(1216)
            draws = sorted(sum(rng.choices(x,k=n))/n for _ in range(20000))
            cell[key+"_rate"] = dict(clusters=n, gain_pct=100*math.expm1(st.mean(x)),
                                     ci95_pct=[100*math.expm1(draws[i]) for i in (499,19499)])
    return result


def close(x,y):
    if type(x) is not type(y):
        return False
    if isinstance(x, float):
        return math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12)
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return x==y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "binary", "model", "tether", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--recheck", action="store_true")
    a = p.parse_args()
    require(__debug__, "trace oracles require assertions")
    data = inputs(a.root)
    report = dict(gates=gates(a.out), launches={})
    groups = defaultdict(list)
    needed = {"tether", "mtp"}
    last = 0
    for rep in range(5):
        for arm in (("mtp","tether") if rep%2 else ("tether","mtp")):
            if arm not in needed:
                continue
            name = f"{rep}-{arm}"
            requests = list(plan(data,rep))
            src, raw, log, stamp = [a.out/f"{name}.{ext}" for ext in ("input.jsonl","jsonl","log","time.json")]
            if not a.recheck:
                cmd = [a.binary.resolve(), a.model, "4" if arm=="tether" else "3", "128"]
                if arm=="tether":
                    cmd.extend(["--tether", a.tether])
                with src.open("x") as f:
                    for r in requests:
                        print(json.dumps(r),file=f)
                start = time.time_ns()
                with src.open("rb") as inp, raw.open("xb") as dst, log.open("xb") as err:
                    subprocess.run(cmd,stdin=inp,stdout=dst,stderr=err,timeout=600,check=True)
                with stamp.open("x") as f:
                    json.dump(dict(command=list(map(str,cmd)),start_ns=start,end_ns=time.time_ns()),f)
            require(read(src) == requests, "scheduling")
            info = json.loads(stamp.read_bytes())
            require(info["end_ns"] > info["start_ns"] > last, "process order")
            last = info["end_ns"]
            report["launches"][name] = dict(start_ns=info["start_ns"],end_ns=last,
                sha256={f.name:digest(f) for f in (src,raw,log,stamp)})
            for (panel,on), batch in parse(raw,requests,data,arm).items():
                series = groups[arm,panel,on]
                if series:
                    for key,row in batch.items():
                        same_path(row,series[0][key])
                series.append(batch)
                print(name,panel,on,json.dumps(measure(batch)),flush=True)
        if rep == 2:
            report["first_three"] = compare(groups, False)
            needed = {k.split(":")[0] for k,s in report["first_three"].items() if s["escalate"]}
            if not needed:
                break
    report["verdict"] = compare(groups, True)
    report["runs"] = {f"{arm}:{panel}:{'graph' if on else 'eager'}":[measure(g) for g in rows]
                      for (arm,panel,on),rows in groups.items()}
    path = a.out/"summary.json"
    if not a.recheck:
        with path.open("x") as f:
            json.dump(report,f,allow_nan=False,indent=2)
    require(close(report,json.loads(path.read_bytes())), "summary changed")


if __name__=="__main__":
    main()
