"""Prepare raw-ID Memra runs and validate their JSONL receipts against the input suite."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import struct

from ada_bench import cases_for, content, score, sha


def words(ids):
    return struct.pack(f"<{len(ids)}I", *ids)


def prepare(root, cases):
    choices = [c for c in cases if c["name"].startswith(("nemo-gmmlu_he:", "nemo-mmlu_prox:"))]
    with (root/"choice.ids").open("wb") as f:
        f.write(words([len(choices)]))
        for c in choices:
            f.write(words([len(c["ids"]), *c["ids"]]))
    for group, kinds in {"speed": ("speed",), "eval": ("quality", "live"),
                         "retrieval": ("long",), "live": ("live",), "extended": ("extended",)}.items():
        with (root/f"{group}.jsonl").open("w") as f:
            for c in cases_for(kinds, root):
                print(json.dumps({k:c[k] for k in ("kind", "name", "ids", "limit")}), file=f)
    for group in ("math", "short-retrieval"):
        with (root/f"{group}.jsonl").open("w") as f:
            for c in cases:
                include = (c["name"].startswith(("nemo-gsm8k:", "qwen-gates-he-math:"))
                           if group == "math" else c["kind"] == "long" and len(c["ids"]) < 16384)
                if include or c["kind"] == "warm":
                    print(json.dumps({k:c[k] for k in ("kind", "name", "ids", "limit")}), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=Path("inputs"))
    p.add_argument("--tokenizer", default="tokenizer.json")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--suite", help="require every prompt in this input JSONL, in order")
    p.add_argument("receipts", type=Path, nargs="*")
    a = p.parse_args()
    cases = json.loads((a.inputs/"cases.json").read_text())
    if a.prepare:
        prepare(a.inputs, cases)
    if not a.receipts:
        return
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    assert [tok.encode(x, add_special_tokens=False).ids for x in "ABCDEFGHIJ"] == [[i] for i in range(32,42)]
    by_name = {c["name"]:c for c in cases}
    if a.suite:
        suite = list(map(json.loads, (a.inputs/f"{a.suite}.jsonl").read_text().splitlines()))
        for c in suite:
            if c["ids"] != by_name[c["name"]]["ids"]:
                raise ValueError("input ID mismatch")
            by_name[c["name"]]["limit"] = c["limit"]
    for path in a.receipts:
        rows = list(map(json.loads, path.read_text().splitlines()))
        cfg = rows.pop(0)
        print(path, cfg)
        if cfg["kind"] != "config" or not rows:
            raise ValueError("missing configuration or output")
        if a.suite and [r["name"] for r in rows] != [c["name"] for c in suite]:
            raise ValueError("missing, reordered or extra rows")
        speeds, rates, outcomes = [], [], Counter()
        with path.with_suffix(".decoded.jsonl").open("w") as out:
            for row in rows:
                c = by_name[row["name"]]
                ids = row["tokens"]
                if row["prompt"] != len(c["ids"]) or row["kind"] != c["kind"] or any(not 0 <= i < tok.get_vocab_size() for i in ids):
                    raise ValueError(row["name"])
                if row["stop"] is not None and row["stop"] != len(ids):
                    raise ValueError("stop offset mismatch")
                if row["processed"] != len(ids) + int(row["stop"] is not None):
                    raise ValueError("invalid token count")
                if a.suite and (row["processed"] > c["limit"] or (row["stop"] is None and row["processed"] != c["limit"])):
                    raise ValueError("truncated or over-budget output")
                text = tok.decode(ids, skip_special_tokens=False)
                row.update(text=text, correct=score(c,text), input_sha256=sha(words(c["ids"])), **content(c,text))
                t = row["token_times_s"]
                if t:
                    row.update(ttft_s=t[0], decode_s=t[-1]-t[0])
                elif row["spec"] and "first_token_ms" in row["spec"]:
                    spec = row["spec"]
                    if spec["round_wall_ms"] and spec["round_wall_ms"][-1][0] != row["processed"]:
                        raise ValueError("speculative commit count differs from token count")
                    row["ttft_s"] = spec["first_token_ms"]/1000
                    row["decode_s"] = row["wall_s"]-row["ttft_s"]
                if c["name"] == "stop" and (not row["correct"] or row["stop"] is None):
                    raise ValueError(f"stop gate failed: {text!r}")
                if c["kind"] == "quality":
                    outcomes[(c["name"].split(":")[0],row["correct"])] += 1
                if c["kind"] == "speed" and row["processed"] == c["limit"]:
                    rates.append(row["processed"]/row["wall_s"])
                    if row.get("decode_s"):
                        speeds.append((row["processed"]-1)/row["decode_s"])
                if c["kind"] in ("long","live") or len(rows) < 10:
                    print(c["name"], row["stop"], text[:70].replace("\n"," "), row["correct"])
                print(json.dumps(row, ensure_ascii=False), file=out)
        print("quality", dict(outcomes), "full-speed rows", len(rates),
              "wall", statistics.geometric_mean(rates) if rates else None,
              "decode", statistics.geometric_mean(speeds) if speeds else None)


if __name__ == "__main__":
    main()
