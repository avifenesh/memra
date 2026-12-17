"""Compare every plain-path Tether prediction with the actual block walk."""
from collections import Counter
import json
from math import isfinite
from statistics import geometric_mean
from struct import Struct
from pathlib import Path
import subprocess
import sys


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def run(out, stem, cases, depth, model, binary, tether, recheck):
    inp, raw = (out / f"{stem}.{ext}" for ext in ("input.jsonl", "jsonl"))
    if not recheck:
        with inp.open("x") as f:
            for case in cases:
                print(json.dumps(case), file=f)
        with inp.open() as source, raw.open("x") as dest, (out / f"{stem}.log").open("x") as log:
            cmd = [binary.resolve(), model, str(depth), "128"]
            if depth:
                cmd.extend(["--tether", tether])
            subprocess.run(cmd, stdin=source, stdout=dest, stderr=log, check=True)
    assert cases == read(inp)
    cfg, *rows = read(raw)
    assert cfg["depth"] == depth and cfg["chunk"] == 128 and cfg["tf32_override"] is None
    assert cfg["drafter"] == ("tether-v4" if depth else "none")
    assert cfg["exl3_trunk_bf16"] and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0"
    for r, c in zip(rows, cases, strict=True):
        assert r["name"] == c["name"] and r["prompt"] == len(c["ids"]) and r["kind"] == c["kind"]
        if c["kind"] == "speed":
            assert len(r["tokens"]) == r["processed"] == c["limit"] == 192 and r["stop"] is None
    return rows


_float = Struct("<f")


def f32(x):
    return _float.unpack(_float.pack(x))[0]


def rate(q, cost):
    if not cost:
        return len(q)
    survival = expected = 1.
    rates = []
    for i, p in enumerate(q, 1):
        # JSON encodes the shortest decimal round-tripping to a Rust f32.
        # Reproduce each rounding, including ties near a width boundary.
        survival = f32(survival * f32(p))
        expected = f32(expected + survival)
        rates.append(f32(expected / f32(f32(cost) + i)))
    return min(len(q), max(2, rates.index(max(rates)) + 1))


def inspect(r, depth):
    tokens = r["tokens"]
    raw = r["inspection"]
    assert len(raw) == len(tokens) - 1 and r["spec"] is None
    metrics = Counter()
    for pos, item in enumerate(raw, 1):
        candidates, path, q = item["candidates"], item["path"], item["q"]
        assert len(candidates) == depth * 16 and len(path) == len(q) == depth
        assert all(0 <= i < 248077 for i in candidates)
        assert all(isfinite(p) and 0 < p <= 1 for p in q)
        for j, pick in enumerate(path):
            ids = candidates[j*16:j*16+16]
            assert len(set(ids)) == 16 and pick in ids
        truth = tokens[pos]
        unary = candidates[0]
        metrics.update({"anchors": 1, "top16": truth in candidates[:16], "unary": truth == unary,
                        "selected": truth == path[0], "rescued": unary != truth == path[0],
                        "lost": unary == truth != path[0]})
        bucket = min(9, int(q[0] * 10))
        metrics[f"n{bucket}"] += 1
        metrics[f"hits{bucket}"] += truth == path[0]
    assert metrics["selected"] == metrics["unary"] + metrics["rescued"] - metrics["lost"]
    return metrics


def verify(trace, r, depth, cost):
    s = r["spec"]
    assert s["fixed_cost"] == cost and not s["adaptive"] and s["cutoff"] == 0
    pos, hist, cuts, drafts = 1, [0] * (depth + 1), 0, 0
    boundaries = s["round_wall_ms"]
    assert len(boundaries) == s["rounds"] + s["plain_steps"]
    assert len(s["block_widths"]) == s["rounds"]
    for (n, kept), (end, _) in zip(s["block_widths"], boundaries):
        item = trace[pos-1]
        assert n == min(depth, len(r["tokens"]) - pos - 1) and 1 <= kept <= n
        assert kept == rate(item["q"][:n], cost), (r["name"], pos, kept, item["q"], cost)
        a = 0
        while a < kept and item["path"][a] == r["tokens"][pos+a]:
            a += 1
        assert end == pos + a + 1, ("plain vs block discrepancy", r["name"], pos, end, a)
        pos = end
        hist[a] += 1
        drafts += kept
        cuts += kept < n
    assert s["plain_steps"] == len(r["tokens"]) - pos in (0, 1)
    assert boundaries[-1][0] == len(r["tokens"]) and s["accept_hist"] == hist
    assert sum(i*n for i,n in enumerate(hist)) == s["accepted"]
    assert drafts == s["drafted"] and cuts == s["guard_stops"]


def campaign(out, cases, depth, *args):
    plain = run(out, "plain", cases, 0, *args)
    control = {r["name"]:r for r in plain}
    unique = [dict(c, inspect=True) for c in cases if c["kind"] == "speed" and c["name"].endswith("-0")]
    assert len(unique) == 8
    diagnostics = run(out, "inspect", unique, depth, *args)
    traces = {}
    total = Counter()
    for r in diagnostics:
        name = r["name"]
        assert control[name]["tokens"] == r["tokens"]
        traces[name[:-1]] = r["inspection"]
        total.update(inspect(r, depth))
    print("first_slot", json.dumps(total, sort_keys=True), flush=True)
    costs = [None, 4.5, 9.0]
    plan = [dict(c, fixed_cost=x) for c in cases
            for x in (costs[::-1] if c["name"].endswith("-1") else costs)]
    rows = run(out, "rates", plan, depth, *args)
    for r, c in zip(rows, plan, strict=True):
        assert all(control[r["name"]][k] == r[k] for k in ("tokens", "processed", "stop", "prompt"))
        if r["kind"] == "speed":
            verify(traces[r["name"][:-1]], r, depth, c["fixed_cost"])
    for cost in costs:
        group = [r for r in rows if r["kind"] == "speed" and r["spec"]["fixed_cost"] == cost]
        assert len(group) == 16
        def summed(k):
            return sum(r["spec"][k] for r in group)
        decode = geometric_mean(191 / (r["wall_s"] - r["spec"]["first_token_ms"]/1000) for r in group)
        wall = geometric_mean(192 / r["wall_s"] for r in group)
        print("cost", cost, "decode", round(decode,3), "wall", round(wall,3),
              {k:summed(k) for k in ("rounds","drafted","accepted","guard_stops")}, flush=True)


if __name__ == "__main__":
    binary, model, tether, inputs, out = map(Path, sys.argv[1:6])
    campaign(out, read(inputs), 4, model, binary, tether, "--recheck" in sys.argv)
