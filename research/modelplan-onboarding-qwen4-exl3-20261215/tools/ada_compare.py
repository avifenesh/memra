"""Recompute the common 16-request, single-stream warmed comparison."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean


def read(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    if rows and rows[0]["kind"] == "config":
        if rows[-1] != {"kind": "complete"}:
            raise ValueError(f"{path}: no completion marker")
        rows = rows[1:-1]
    if [r["kind"] for r in rows] != ["warm"] * 10 + ["speed"] * 16:
        raise ValueError(f"{path}: expected two warmups, eight primes and 16 timed requests")
    for r in rows:
        if r.get("cached", 0) != 0 or not r.get("length_match", True):
            raise ValueError(f"{path}: cache hit or input mismatch")
    timed = rows[10:]
    keys = [(r["name"], r["input_sha256"], r["prompt"]) for r in timed]
    hashes = [k[1] for k in keys]
    if (len(set(hashes)) != 8 or hashes[:8] != hashes[15:7:-1]
            or hashes[:8] != [r["input_sha256"] for r in rows[2:10]]):
        raise ValueError(f"{path}: priming or reverse order differs")
    for r in timed:
        if r.get("processed", r.get("n")) != 192 or r.get("stop") is not None:
            raise ValueError(f"{path}: incomplete request {r['name']}")
    return keys, timed


def compare(paths):
    reference = None
    print("file\tdecode_tok_s\twall_tok_s\tttft_ms\trepeat_matches")
    for path in paths:
        keys, rows = read(path)
        if reference is None:
            reference = keys
        if keys != reference:
            raise ValueError(f"{path}: different prompt IDs, names or lengths")
        decode = geometric_mean(191 / r["decode_s"] for r in rows)
        wall = geometric_mean(192 / r["wall_s"] for r in rows)
        ttft = geometric_mean(1000 * r["ttft_s"] for r in rows)
        repeats = sum(x["text"] == y["text"] for x, y in zip(rows[:8], reversed(rows)))
        print(f"{path}\t{decode:.3f}\t{wall:.3f}\t{ttft:.3f}\t{repeats}/8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    compare(parser.parse_args().paths)
