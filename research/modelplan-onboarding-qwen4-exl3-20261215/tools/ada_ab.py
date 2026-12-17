"""Interleave Memra binaries or compare Memra to ExLlamaV3 under a GPU lease."""
import argparse
import json
from pathlib import Path
from statistics import median, geometric_mean

from ada_campaign import compare, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("--other", type=Path, help="second Memra binary; default ExLlamaV3")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--tether", type=Path, help="Tether v4 on both Memra arms")
    mode.add_argument("--dflash2", type=Path, help="DFlash2 on both Memra arms")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--other-depth", type=int)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--trunk", choices=["bf16", "f32"], default="bf16")
    p.add_argument("--kv", type=int, choices=[8, 16], default=16)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--inputs", type=Path, default=Path("inputs"))
    p.add_argument("--seams", default="kvq,idxq=q8,trunkw8=0")
    p.add_argument("--pairs", type=int, choices=[3, 5], default=3)
    a = p.parse_args()
    block = a.tether or a.dflash2
    if block:
        limit = 8 if a.tether else 7
        if not a.other or not 1 <= a.depth <= limit or a.other_depth not in (None, a.depth):
            p.error(f"block A/B requires --other and the same depth in 1..{limit} on both arms")
    a.out.mkdir(parents=True, exist_ok=True)
    arms = [[], []]
    ref = None
    counters = None
    for i in range(a.pairs):
        for j in (i % 2, 1 - i % 2):
            label = f"p{i+1}-{'b' if j else 'a'}"
            a.engine = "exl" if j and not a.other else "memra"
            a.bin = a.other if j else a.native
            depth = a.other_depth if j and a.other_depth is not None else a.depth
            path = run(a, label, "speed", depth)
            if a.engine == "memra":
                if block:
                    cfg, *rows = map(json.loads, path.read_text().splitlines())
                    name = "tether-v4" if a.tether else "dflash2"
                    if cfg["drafter"] != name or cfg["depth"] != depth or len(rows) != 26:
                        raise ValueError(f"{path}: unexpected arm or request count")
                    counts = [(r["name"], *(r["spec"][k] for k in ("accepted", "drafted", "rounds")))
                              for r in rows]
                    if counters is None:
                        counters = counts
                    if counts != counters:
                        raise ValueError(f"{path}: acceptance changed")
                if ref:
                    compare(ref, path)
                else:
                    ref = path
                path = path.with_suffix(".decoded.jsonl")
            arms[j].append(json.loads(path.with_suffix(".metrics.json").read_text()))
    all_results = arms[0]+arms[1]
    common = set.intersection(*(set(r) for r in all_results))
    if block and len(common) != 16:
        raise RuntimeError("block A/B requires all 16 timed requests")
    if not common:
        raise RuntimeError("no common full sequences")
    for name in common:
        if len({r[name]["sha"] for r in all_results}) != 1:
            raise RuntimeError(f"different prompt IDs: {name}")
    result = {"matched": sorted(common), "excluded": sorted(set.union(*(set(r) for r in all_results))-common)}
    for metric in ("decode", "wall", "ttft_ms"):
        left,right = [[geometric_mean(row[k][metric] for k in sorted(common)) for row in arm] for arm in arms]
        result[metric] = dict(a=left, b=right, median_a=median(left), median_b=median(right),
                              median_paired_ratio=median(x/y for x,y in zip(left,right)))
    (a.out/"summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
