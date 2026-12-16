"""Retain exact-ID math scores and completion digests without worked solutions."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from ada_bench import score
from ada_native import words


def export(root, source, dest):
    questions = {c["name"]: c for c in json.loads((root/"cases.json").read_text())}
    suite = list(map(json.loads, (root/"math.jsonl").read_text().splitlines()))
    data = list(map(json.loads, source.read_text().splitlines()))
    if data and data[0]["kind"] == "config":
        if data[-1] != {"kind":"complete"}:
            raise ValueError(f"incomplete {source}")
        data = data[1:-1]
    if [r["name"] for r in data] != [q["name"] for q in suite]:
        raise ValueError("unmatched inputs")
    rows = []
    for r, q in zip(data, suite):
        case = questions[q["name"]]
        if (case["ids"] != q["ids"] or r["prompt"] != len(q["ids"]) or r["kind"] != case["kind"]
                or r["input_sha256"] != hashlib.sha256(words(q["ids"])).hexdigest()
                or r.get("cached") or not r.get("length_match", True)):
            raise ValueError(f"mismatched or cached prompt: {q['name']}")
        if r["kind"] == "warm":
            continue
        if q["limit"] != 1024 or r.get("limit", 1024) != 1024 or score(case, r["text"]) != r["correct"]:
            raise ValueError(f"budget or score mismatch: {q['name']}")
        clean = {k:r[k] for k in ("name","kind","input_sha256","prompt","n","processed",
                 "stop","finish","cached","correct","wall_s","decode_s","ttft_s") if k in r}
        clean["limit"] = q["limit"]
        clean["text_sha256"] = hashlib.sha256(r["text"].encode()).hexdigest()
        line = re.search(r"(?:Answer|תשובה סופית)\s*:\s*-?[\d,]+(?:\.\d+)?\.?\s*$", r["text"], re.I)
        clean["final_answer"] = line[0].strip() if line else None
        rows.append(clean)
    if len(rows) != 40 or len({r["name"] for r in rows}) != 40:
        raise ValueError("expected 40 distinct problems")
    with dest.open("x") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
    print(dest, sum(r["correct"] for r in rows), "of 40")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    export(**vars(parser.parse_args()))
