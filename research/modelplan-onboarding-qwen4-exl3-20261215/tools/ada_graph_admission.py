"""Matched fixed, confidence-gated and graph arms on frozen short and historical IDs."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
from random import Random
import statistics as st
import subprocess
import time

from ada_admission import check_widths, read
from ada_tether_inspect import f32


def require(test, msg):
    if not test:
        raise ValueError(msg)


def inputs(root):
    short = read(root / "warmed/speed.jsonl")
    history = read(root / "cross-1/inputs.jsonl")
    require(len(short) == 26 and len(history) == 24 and history[:10] == short[:10], "unexpected inputs")
    plain = read(root / "results-1/published/speed/speed-k0.jsonl")[1:]
    prior = read(root / "cross-1/plain.jsonl")[1:]
    require(len(plain) == 26 and len(prior) == 24, "missing control")
    names = [r["name"] for r in short + history[10:]]
    refs = {r["name"]: r for r in plain + prior[10:]}
    require(len(set(names)) == len(refs) == 40 and set(names) == set(refs), "control IDs")
    for r in short[10:] + history[10:]:
        a = refs[r["name"]]
        require(r["kind"] == a["kind"] and a["prompt"] == len(r["ids"]) and
                len(a["tokens"]) == a["processed"] == r["limit"] and a["stop"] is None, r["name"])
    traces = {r["name"][:-1]: r["inspection"] for r in read(root / "inspect-3/inspect.jsonl")[1:]}
    require(len(traces) == 8, "missing inspection")
    return short, history[10:], refs, traces


def schedule(data, arm, rep, both=True):
    short, history, _, _ = data
    tether = arm == "tether"
    # All historical continuations get a separate full-budget prime to fault
    # in their NG8 pages. First-pass IO must not favor the second arm.
    for c in short[:10] + history:
        audit = tether and c["name"] in ("prime-queue-0", "multiturn_refactor_t3")
        yield "prime", dict(c, kind="warm", draft_graph=audit, audit_graph=audit, cutoff=0.35)
    for panel in ((history, short[10:]) if rep % 2 else (short[10:], history)):
        for i, c in enumerate(panel):
            order = [False, True] if both else [True]
            flip = int(c["name"].endswith("-1")) if c["kind"] == "speed" else i % 2
            if (flip + rep) % 2:
                order.reverse()
            for trial in order:
                yield ("graph" if trial else "eager") if tether else ("guard" if trial else "fixed"), dict(
                    c, draft_graph=tether and trial, audit_graph=False,
                    cutoff=0.35 if tether or trial else 0.0)


def counters(row, depth, trace=None):
    """Validate counted acceptances, including the MTP final fully accepted tail."""
    s = row["spec"]
    ends = [t for t, _ in s["round_wall_ms"]]
    require(len(ends) == s["rounds"] + s["plain_steps"] and ends[-1] == row["processed"], "round count")
    require(sum(s["accept_hist"]) == s["rounds"] and len(s["accept_hist"]) == depth + 1 and
            sum(i*n for i, n in enumerate(s["accept_hist"])) == s["accepted"] <= s["drafted"],
            "acceptance histogram")
    require(math.isclose(s["draft_ms"], s["chain_ms"] + s["draft_prefill_ms"] + s["replay_ms"],
                         abs_tol=1e-6), "draft timing")
    if depth == 3:
        require(not s["block_widths"] and not s["plain_steps"] and not s["draft_graph_rounds"]
                and 0 <= s["zero_draft_rounds"] <= s["guard_stops"] <= s["rounds"], "MTP guard")
        increments = [y - x for x, y in zip([1] + ends[:-1], ends, strict=True)]
        require(all(1 <= n <= 4 for n in increments), "invalid MTP boundary")
        hist = Counter(n - 1 for n in increments)
        extra = s["accepted"] + s["rounds"] - row["processed"] + 1
        require(extra in (0, 1), "MTP last token")
        if extra:
            hist[increments[-1] - 1] -= 1
            hist[increments[-1]] += 1
        require([hist[i] for i in range(depth+1)] == s["accept_hist"], "MTP tail histogram")
        require(depth * (s["rounds"] - s["guard_stops"]) +
                (s["guard_stops"] - s["zero_draft_rounds"]) <= s["drafted"] <=
                depth * s["rounds"] - s["guard_stops"] - (depth - 1) * s["zero_draft_rounds"],
                "MTP draft widths")
        if not s["cutoff"]:
            require(not s["guard_stops"] and s["drafted"] == depth * s["rounds"], "MTP fixed depth")
        return
    check_widths(s, depth, row["processed"])
    active = sum(n == depth for n, _ in s["block_widths"][1:])
    require(active > 0 and s["draft_graph_rounds"] == (active if s["draft_graph"] else 0)
            and s["replay_ms"] == s["draft_prefill_ms"] == 0, "Tether graph replay")
    if trace is not None:
        pos = 1
        for (n, keep), end in zip(s["block_widths"], ends):
            item = trace[pos-1]
            expected, cumulative = n, 1.
            for i, q in enumerate(item["q"][:n]):
                cumulative = f32(cumulative * f32(q))
                if cumulative < f32(0.35):
                    expected = max(i, 1)
                    break
            require(expected == keep, "Tether confidence prefix")
            accepted = 0
            while accepted < keep and item["path"][accepted] == row["tokens"][pos + accepted]:
                accepted += 1
            require(end == pos + accepted + 1, "Tether target boundary")
            pos = end


def parse(raw, plan, data, arm):
    short, history, refs, traces = data
    cfg, *rows = read(raw)
    tether = arm == "tether"
    k = 4 if tether else 3
    require(cfg["kind"] == "config" and cfg["depth"] == k and cfg["chunk"] == 128
            and cfg["exl3_trunk_bf16"] and cfg["tf32_override"] is None
            and cfg["mtp_loaded"] is (not tether) and not cfg["mtp_defer"]
            and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0"
            and cfg["drafter"] == ("tether-v4" if tether else "mtp")
            and cfg["tokens_in_vocab"] == 248077 and cfg["draft_width"] == 248320
            and cfg["target_pool_bytes"]["used"] == (20291052168 if tether else 21014973064)
            and cfg["loaded_pool_bytes"]["used"] == (21078181128 if tether else 21014973064), "configuration")
    groups = defaultdict(dict)
    for (label, req), row in zip(plan, rows, strict=True):
        name, s = req["name"], row["spec"]
        require(s["draft_graph"] is req["draft_graph"] and s["audit_graph"] is req["audit_graph"]
                and s["fixed_cost"] is None and not s["adaptive"]
                and math.isclose(s["cutoff"], req["cutoff"], abs_tol=1e-6), "policy")
        require(all(row[key] == refs[name][key] for key in ("name", "prompt", "processed", "tokens", "stop"))
                and row["kind"] == req["kind"] and row["prompt"] == len(req["ids"])
                and row["capacity"] == row["prompt"] + req["limit"] + k + 4, name)
        if label == "prime":
            if req["audit_graph"]:
                require(s["draft_graph_rounds"] > 0, "no bitwise comparisons")
            continue
        counters(row, k, traces[name[:-1]] if row["kind"] == "speed" and tether else None)
        group = groups[(row["kind"], label)]
        require(name not in group, "duplicate")
        group[name] = row
    for suite, panel in (("speed", short[10:]), ("suite", history)):
        for label in {tag for tag, _ in plan} - {"prime"}:
            require(set(groups[suite, label]) == {r["name"] for r in panel}, "incomplete panel")
        if (suite, "eager") in groups:
            for name, a in groups[suite, "eager"].items():
                same_path(a, groups[suite, "graph"][name])
    return groups


def same_path(a, b):
    x, y = a["spec"], b["spec"]
    require(all(x[key] == y[key] for key in ("rounds", "drafted", "accepted", "block_widths", "plain_steps",
            "accept_hist", "guard_stops", "zero_draft_rounds")) and
            [v[0] for v in x["round_wall_ms"]] == [v[0] for v in y["round_wall_ms"]], a["name"])


def elapsed(row):
    return row["wall_s"] - row["spec"]["first_token_ms"] * 0.001


def measure(group):
    values = list(group.values())
    def total(key):
        return sum(v["spec"][key] for v in values)
    n = total("rounds")
    return dict(requests=len(values), processed=sum(r["processed"] for r in values),
                decode=st.geometric_mean((r["processed"] - 1) / elapsed(r) for r in values),
                wall=st.geometric_mean(r["processed"] / r["wall_s"] for r in values),
                ttft_ms=st.median(r["spec"]["first_token_ms"] for r in values),
                rounds=n, drafted=total("drafted"), accepted=total("accepted"),
                actual_yield=sum(r["processed"]-1-r["spec"]["plain_steps"] for r in values) / n,
                accepted_plus_one=1+total("accepted")/n, graph_rounds=total("draft_graph_rounds"),
                peak_live_bytes=max(r["request_pool_bytes"]["peak_used"] for r in values),
                **{key: total(key)/n for key in ("verify_ms", "chain_ms", "replay_ms", "rewind_ms")})


def launch(args, data, arm, rep, both):
    name = f"{rep}-{arm}"
    plan = list(schedule(data, arm, rep, both))
    src, raw, log, stamps = [args.out / f"{name}.{ext}" for ext in ("input.jsonl", "jsonl", "log", "time.json")]
    if not args.recheck:
        cmd = [args.binary.resolve(), args.model, "4" if arm == "tether" else "3", "128"]
        if arm == "tether":
            cmd.extend(["--tether", args.tether])
        with src.open("x") as f:
            for _, req in plan:
                print(json.dumps(req), file=f)
        start = time.time_ns()
        with src.open("rb") as inp, raw.open("xb") as out, log.open("xb") as err:
            subprocess.run(cmd, stdin=inp, stdout=out, stderr=err, check=True, timeout=600)
        with stamps.open("x") as f:
            json.dump(dict(start_ns=start, end_ns=time.time_ns(), command=list(map(str, cmd))), f)
    require(read(src) == [c for _, c in plan], "request order")
    rows = parse(raw, plan, data, arm)
    meta = json.loads(stamps.read_bytes())
    require(meta["end_ns"] > meta["start_ns"], "launch times")
    return rows, dict(start_ns=meta["start_ns"], end_ns=meta["end_ns"],
                      sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (src, raw, log, stamps)})


def decision(groups):
    result = {}
    for panel in ("speed", "suite"):
        for a, b in (("eager", "graph"), ("fixed", "guard"), ("guard", "graph")):
            arms = [groups[panel, x] for x in (a, b)]
            n = min(map(len, arms))
            if n < 3:
                continue
            v = [[measure(r)["decode"] for r in g[:n]] for g in arms]
            spread = [(max(x) - min(x))/st.median(x) for x in v]
            ratios = [y/x - 1 for x, y in zip(*v, strict=True)]
            flags = []
            if max(spread) > 0.005:
                flags.append("within-arm spread > 0.5%")
            if abs(st.median(ratios)) <= 2*math.hypot(*spread):
                flags.append("within 2x pooled spread")
            result[f"{panel}:{b}/{a}"] = dict(n=n, spreads=spread, reasons=flags, gains=ratios,
                median_gain=st.median(ratios), median_decode=list(map(st.median, v)))
    return result


def paired(groups):
    summary = {}
    for panel in ("speed", "suite"):
        for a, b in (("eager", "graph"), ("fixed", "guard"), ("guard", "graph")):
            x, y = groups[panel, a], groups[panel, b]
            deltas = defaultdict(lambda: defaultdict(list))
            for g, h in zip(x, y):
                require(g.keys() == h.keys(), "unpaired rows")
                for name in g:
                    key = name.rsplit("-", 1)[0] if panel == "speed" else name.split("_t", 1)[0] if name.startswith("multiturn_") else name
                    for metric, fn in (("decode", elapsed), ("wall", lambda r: r["wall_s"])):
                        deltas[metric][key].append(math.log(fn(g[name]) / fn(h[name])))
            for metric, clusters in deltas.items():
                rng = Random(1215)
                values = [st.mean(clusters[k]) for k in sorted(clusters)]
                n = len(values)
                require(n == (8 if panel == "speed" else 12), "prompt clusters")
                draws = sorted(st.mean(rng.choices(values, k=n)) for _ in range(20000))
                summary[f"{panel}:{metric}:{b}/{a}"] = dict(clusters=n, repetitions=min(len(x),len(y)),
                    gain_pct=100*math.expm1(st.mean(values)), ci95_pct=[100*math.expm1(draws[i]) for i in (499,19499)])
    return summary


def main():
    p = argparse.ArgumentParser()
    for field in ("root", "binary", "model", "tether", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--recheck", action="store_true")
    args = p.parse_args()
    data = inputs(args.root)
    groups, processes = defaultdict(list), {}
    wanted = {"tether": True, "mtp": True}
    for rep in range(5):
        for arm in (("tether", "mtp") if rep % 2 == 0 else ("mtp", "tether")):
            if arm not in wanted:
                continue
            rows, meta = launch(args, data, arm, rep, wanted[arm])
            processes[f"{rep}-{arm}"] = meta
            for key, group in rows.items():
                if groups[key]:
                    for name, row in group.items():
                        same_path(row, groups[key][0][name])
                groups[key].append(group)
                print(rep, *key, json.dumps(measure(group)), flush=True)
        if rep == 2:
            escalation = decision(groups)
            needed = {k.split(":")[1] for k, v in escalation.items() if v["reasons"]}
            wanted = {arm: pair in needed for arm, pair in (("tether", "graph/eager"), ("mtp", "guard/fixed"))
                      if pair in needed or "graph/guard" in needed}
            print("escalation", json.dumps(escalation), flush=True)
            if not wanted:
                break
    report = dict(launches=processes, escalation=escalation, decision=decision(groups),
                  rates={":".join(k): [measure(r) for r in v] for k, v in groups.items()}, paired=paired(groups))
    dest = args.out / "summary.json"
    if not args.recheck:
        with dest.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
    require(report == json.loads(dest.read_bytes()), "summary changed")


if __name__ == "__main__":
    main()
