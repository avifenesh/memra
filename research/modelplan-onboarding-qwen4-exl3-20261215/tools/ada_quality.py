"""Compare BF16 panel receipts by document, or test emitted merge_intervals code."""
import argparse
import ast
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np


def panel(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    if rows[-1] != {"kind":"complete"}:
        raise ValueError(f"{path} incomplete")
    rows = [r for r in rows if r["kind"]=="panel"]
    if [r["index"] for r in rows] != list(range(288)):
        raise ValueError("expected the full panel in order")
    data = np.asarray([[r[k] for k in ("kl_kept","kl_tail","top1")] for r in rows], dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("invalid metrics")
    return [(r["domain"],r["chunk"]) for r in rows], data


def paired(baseline, candidate):
    keys,a = panel(baseline)
    right,b = panel(candidate)
    if keys != right:
        raise ValueError("mismatched domains/chunks")
    print(baseline, "->", candidate)
    rng = np.random.default_rng(4090)
    samples = []
    for name, count in (("wiki",24), ("code",12)):
        groups = defaultdict(list)
        for i,(domain,chunk) in enumerate(keys):
            if domain==name:
                groups[chunk].append(i)
        if len(groups)!=count or any(len(g)!=8 for g in groups.values()):
            raise ValueError("unexpected document coverage")
        rows = np.array(list(groups.values()))
        # Resample documents within domain; eight nested contexts per document.
        delta = (b-a)[rows].mean(axis=1)
        samples.append(delta[rng.integers(count,size=(10000,count))].sum(axis=1))
        print(name, "kept KL, tail KL, top1", a[rows].mean(axis=(0,1)), b[rows].mean(axis=(0,1)))
    print("all",a.mean(axis=0),b.mean(axis=0))
    print("difference", (b-a).mean(axis=0), "paired percentile 95% intervals",
           np.quantile(sum(samples)/36, [0.025, 0.975], axis=0))


def paired_choices(baseline, candidate):
    def load(path):
        rows = list(map(json.loads, path.read_text().splitlines()))
        if rows[0]["kind"] != "config" or rows[-1] != {"kind": "complete"}:
            raise ValueError(f"incomplete: {path}")
        rows = [r for r in rows if r["kind"] == "choice"]
        if len(rows) != 120 or len({r["name"] for r in rows}) != 120:
            raise ValueError("expected 120 distinct questions")
        for r in rows:
            scores = np.asarray(r["scores"], dtype=float)
            if (scores.ndim != 1 or not 2 <= scores.size <= 10 or not np.isfinite(scores).all()
                    or r["letter"] != "ABCDEFGHIJ"[scores.argmax()] or type(r["correct"]) is not bool):
                raise ValueError(r["name"])
        return rows

    a, b = load(baseline), load(candidate)
    for x, y in zip(a, b):
        if (x["name"] != y["name"] or x["input_sha256"] != y["input_sha256"]
                or len(x["scores"]) != len(y["scores"])
                or (x["letter"] == y["letter"] and x["correct"] != y["correct"])
                or (x["letter"] != y["letter"] and x["correct"] and y["correct"])):
            raise ValueError(f"unmatched question or answer key: {x['name']}")
    wins = sum(y["correct"] > x["correct"] for x, y in zip(a, b))
    losses = sum(x["correct"] > y["correct"] for x, y in zip(a, b))
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    print("choices", sum(x["correct"] for x in a), "->", sum(y["correct"] for y in b),
          "same letter", sum(x["letter"] == y["letter"] for x, y in zip(a, b)),
          "wins", wins, "losses", losses, "exact two-sided p", p)


def code_gate(text):
    for block in re.findall(r"```(?:py(?:thon)?)?\s*\n(.*?)```",text,re.S|re.I):
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue
        fn = next((x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="merge_intervals"),None)
        if fn is None:
            continue
        # Run only the requested function in a disposable, offline Linux namespace.
        program = "from __future__ import annotations\n" + ast.unparse(fn) + """
for x, expected in [
    ([[1,3],[2,6],[8,10]], [[1,6],[8,10]]),
    ([], []), ([[3,3]], [[3,3]]),
    ([[9,12],[2,4],[3,11]], [[2,12]]),
    ([[1,4],[4,5]], [[1,5]]),
    ([[-2,4],[-1,0],[7,8]], [[-2,4],[7,8]]),
    ([[1,2],[1,2],[5,6]], [[1,2],[5,6]])]:
    assert merge_intervals(x) == expected
print('passed 7')
"""
        result = subprocess.run(["bwrap","--unshare-all","--die-with-parent","--new-session","--clearenv",
                                 "--ro-bind","/usr","/usr","--symlink","usr/lib","/lib","--symlink",
                                 "usr/lib64","/lib64","--tmpfs","/tmp","--chdir","/tmp",
                                 "/usr/bin/prlimit","--as=134217728","--cpu=2","--nproc=1","--fsize=0","--",
                                 "/usr/bin/python3","-IS","-"], input=program, text=True,
                                capture_output=True,timeout=5)
        if result.stderr.startswith(("bwrap:", "prlimit:")):
            raise RuntimeError(result.stderr)
        return result.returncode==0 and result.stdout.strip()=="passed 7"
    return None


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,nargs=2)
    p.add_argument("--choices",type=Path,nargs=2)
    p.add_argument("--code",type=Path,nargs="+")
    a=p.parse_args()
    if a.panel:
        paired(*a.panel)
    if a.choices:
        paired_choices(*a.choices)
    for path in a.code or []:
        row, = [r for r in map(json.loads,path.read_text().splitlines()) if r.get("name")=="py"]
        print(path, "merge_intervals:",code_gate(row["text"]))
