"""Audit float-cache generation and the paired ExLlamaV3 KV comparison."""
import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import geometric_mean, mean

import numpy as np

from ada_bench import score
from ada_native import words


TARGETS = {"24gb": "4e8f6e748ae644b773321b11501eb954c24095cdac506a6bba83fc08dbaf4571",
           "443": "ad610adc0a86c6988079cc009ac8564fbcac23b08a0a49d5d7ae9ef0d0c3e6e1"}
BUILD = "e0719adc677839653d96ee1400e41c64c6f84124b8adb10e439d6c37e00eef71"
SEAMS = "kvq=0,idxq=f32,trunkw8=0,graph=0"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check_row(x, req):
    n = x["processed"]
    check(x["name"] == req["name"] and x["kind"] == req["kind"] and
          x["prompt"] == len(req["ids"]) and 0 < n <= req["limit"] and
          len(x["tokens"]) + int(x["stop"] is not None) == n and
          (n == req["limit"] if x["stop"] is None else x["stop"] == n-1)
          and all(0 <= v < 248077 and v not in (248044,248046) for v in x["tokens"]), req["name"])
    if x["name"] == "stop":
        check(n == 2 and x["tokens"] == [22] and x["stop"] == 1, "EOS")
    if x["kind"] == "long":
        check(x["tokens"] == [53,55,12,22,18,19,24,17,16] and x["stop"] == 9,
              "expected only VX-734921 and stop")
    if x["spec"] is not None:
        s = x["spec"]
        ends = [1]+[end for end,_ in s["round_wall_ms"]]
        sizes = [b-a for a,b in zip(ends, ends[1:])]
        last_extra = s["accepted"] - sum(d-1 for d in sizes)
        check(s["drafted"] == 2*s["rounds"] and len(sizes) == s["rounds"] and ends[-1] == n
              and all(1 <= d <= 3 for d in sizes) and last_extra in (0,1)
              and (not last_extra or sizes[-1] < 3), "invalid MTP accounting")
    else:
        ts = x["token_times_s"]
        check(len(ts) == n and 0 < ts[0] <= ts[-1] <= x["wall_s"], "plain timing")


def metrics(rows):
    warm, timed = rows[:10], rows[10:]
    check(len(timed) == 16 and all(r["kind"] == "speed" and r["processed"] == 192
          and r["stop"] is None for r in timed), "short measurement")
    check(all(x["tokens"] == y["tokens"] == z["tokens"]
              for x,y,z in zip(warm[2:], timed[:8], reversed(timed[8:]), strict=True)), "repeats")
    def decode(r):
        t = r["token_times_s"]
        return t[-1]-t[0] if t else r["wall_s"] - r["spec"]["first_token_ms"]/1000
    result = dict(decode=geometric_mean(191/decode(r) for r in timed),
                  wall=geometric_mean(192/r["wall_s"] for r in timed), timed=len(timed))
    if timed[0]["spec"] is not None:
        for key in ("rounds", "accepted", "drafted"):
            result[key] = sum(r["spec"][key] for r in timed)
        result["yield"] = 191*len(timed)/result["rounds"]
    return result


def generation(controls, tag, root, continuation=None, trunk="bf16"):
    report = {}
    for suite, sub, expected in (("test","edges-v2",18),("speed","warmed",26),("short-retrieval","inputs",4)):
        src = controls/sub/f"{suite}.jsonl"
        inputs = read(src)
        check(len(inputs) == expected, suite)
        split = continuation is not None and suite == "speed"
        entry = report[suite] = dict(input_sha256=sha(src), split=split)
        streams = []
        for k in (0,2):
            primary = continuation if continuation and suite == "short-retrieval" else root
            path = primary/f"{suite}-k{k}.jsonl"
            cfg, *rows = read(path)
            meta = json.loads(path.with_suffix(".meta.json").read_bytes())
            check(meta["inputs"] == sha(src) and meta["binary"] == BUILD and
                  meta["manifest"] == TARGETS[tag] and meta["settings"] ==
                  {"MEMRA_Q4E_EXL3_TRUNK":trunk,"MEMRA_Q4E_SEAMS":SEAMS} and
                  cfg["depth"] == k and cfg["chunk"] == 128 and cfg["seams"] == SEAMS and
                  cfg["tokens_in_vocab"] == 248077 and cfg["draft_width"] == 248320 and
                  cfg["exl3_trunk_bf16"] is (trunk == "bf16"), str(path))
            evidence = dict(raw_sha256=sha(path))
            if split and k:
                more = continuation/path.name
                joined = json.loads((continuation/"continuation.json").read_bytes())
                tail_input = continuation/"suffix-inputs/speed.jsonl"
                cfg2, *extra = read(more)
                m2 = json.loads(more.with_suffix(".meta.json").read_bytes())
                expected_cfg = ("kind","chunk","seams","depth","exl3_trunk_bf16","tokens_in_vocab","draft_width","total_bytes")
                check(all(cfg2[y] == cfg[y] for y in expected_cfg) and all(
                    m2[y] == meta[y] for y in ("binary","manifest","settings","command")), "restart arithmetic")
                check(len(rows) == 21 and len(extra) == 15 and read(tail_input) == inputs[:10]+inputs[21:]
                      and m2["inputs"] == sha(tail_input) and joined == dict(plain_sha256=sha(root/"speed-k0.jsonl"),
                      interrupted_sha256=sha(path), resumed_sha256=sha(more), original_input_sha256=sha(src),
                      resumed_input_sha256=sha(tail_input), original_timed=[r["name"] for r in rows[10:]],
                      resumed_timed=[r["name"] for r in extra[10:]], matched=26, split_process=True), "join")
                for x,y,q in zip(rows[:10], extra[:10], inputs[:10], strict=True):
                    check_row(y,q)
                    check(all(y[t] == x[t] for t in ("tokens","stop","processed")), "restart warmup")
                rows.extend(extra[10:])
                evidence.update(continuation_sha256=sha(more), measured_by_process=[11,5])
            for x,q in zip(rows, inputs, strict=True):
                check((x["spec"] is not None) == bool(k), "drafter")
                check_row(x,q)
            if suite == "speed":
                evidence.update(metrics(rows))
            entry[f"k{k}"] = evidence
            streams.append(rows)
        check(all(all(x[k] == y[k] for k in ("tokens","stop","processed"))
                  for x,y in zip(*streams,strict=True)), "plain/spec divergence")
        entry["matched"] = expected
    return report


def exl(controls, math, root, tag):
    def load(path, kv, draft):
        cfg, *data = read(path)
        check(cfg["kind"] == "config" and data.pop() == {"kind":"complete"} and
              cfg["meta"]["version"] == "1.7.4" and cfg["meta"]["fused"] == 40, "configuration")
        args = cfg["args"]
        check(args["model"].endswith("drinkme-q4-"+tag) and args["kv"] == kv and args["draft"] == draft
              and args["context"] == 16384 and args["chunk"] == 1024 and not args["ram"], "launch")
        return data
    result = {}
    questions = {q["name"]:q for q in json.loads((math/"cases.json").read_bytes())}
    for kv in (16,8):
        path = root/f"exl-math-{kv}/math-k2.jsonl"
        meta = json.loads(path.with_suffix(".meta.json").read_bytes())
        check(meta["inputs"] == sha(math/"cases.json") and meta["manifest"] == TARGETS[tag], "math identity")
        data = load(path,kv,2)
        check(len(data) == 42, "math coverage")
        missed, value_misses = {}, []
        for r, q in zip(data,read(math/"math.jsonl"),strict=True):
            c = questions[q["name"]]
            check(r["name"] == q["name"] and r["prompt"] == len(q["ids"]) and q["ids"] == c["ids"]
                  and r["input_sha256"] == sha256(words(q["ids"])).hexdigest() and not r["cached"]
                  and r["kind"] == c["kind"] and r["limit"] == q["limit"], "math input")
            if r["kind"] == "warm":
                continue
            check(r["limit"] == 1024 and 0 < r["n"] <= 1024 and r["correct"] == score(c,r["text"]), "math")
            if not r["correct"]:
                # Keep the strict result authoritative; also isolate formatting-only misses.
                m = re.fullmatch(r"(?:Answer|תשובה סופית)\s*:\s*(-?[\d,]+(?:\.\d+)?)\.?",
                                 r["text"].strip().splitlines()[-1].strip("* ").strip(), re.I)
                missed[q["name"]] = m[1] if m else None
                if not m or Decimal(m[1].replace(",","")) != Decimal(c["answer"]):
                    value_misses.append(r["name"])
        result[f"math_kv{kv}"] = dict(sha256=sha(path), strict=40-len(missed), strict_misses=missed,
                                    numeric=40-len(value_misses), numeric_misses=value_misses)
    base = controls/"inputs"
    path = root/"exl-q8.jsonl"
    data = load(path,8,0)
    check(len(data) == 412, "q8 coverage")
    for x,q in zip(data[:4],read(base/"short-retrieval.jsonl"),strict=True):
        check(x["name"] == q["name"] and x["prompt"] == len(q["ids"]) and not x["cached"]
              and x["input_sha256"] == sha256(words(q["ids"])).hexdigest()
              and (q["kind"] == "warm" or (re.findall(r"\bVX-\d+\b",x["text"]) == ["VX-734921"]
                   and x["retrieved"] and x["correct"] == (x["text"].strip() == "VX-734921"))), "retrieval")
    choices = [q for q in json.loads((base/"cases.json").read_bytes())
               if q["name"].startswith(("nemo-gmmlu_he:", "nemo-mmlu_prox:"))]
    for x,q in zip(data[4:124],choices,strict=True):
        labels = re.findall(r"^([A-J])\. ",q["user"],re.M)
        check(x["name"] == q["name"] and x["input_sha256"] == sha256(words(q["ids"])).hexdigest()
              and np.isfinite(x["scores"]).all() and len(x["scores"]) == len(labels)
              and labels[int(np.argmax(x["scores"]))] == x["letter"] and
              (x["letter"] == q["answer"]) == x["correct"], "choice")
    panel = data[124:]
    with np.load(base/"panel.npz", allow_pickle=False) as p:
        check(len(p["top"]) == len(panel) == 288 and all(
            r["kind"] == "panel" and r["index"] == i and r["domain"] == p["labels"][i]
            and r["chunk"] == p["chunk"][i] and np.isfinite([r["kl_tail"],r["kl_kept"]]).all()
            and type(r["top1"]) is bool for i,r in enumerate(panel)), "fidelity panel")
    result["plain_kv8"] = dict(sha256=sha(path), retrieved=2, strict_retrieval=sum(r["correct"] for r in data[2:4]),
                               choice=sum(r["correct"] for r in data[4:124]),
                               top1=sum(r["top1"] for r in panel), kl_tail=mean(r["kl_tail"] for r in panel))
    return result


def main():
    p = argparse.ArgumentParser()
    for name in ("controls","math","original","later"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    report = {}
    for tag in TARGETS:
        root = (args.original if tag == "24gb" else args.later)/tag
        ext = args.later/tag/"bf16-float-cache" if tag == "24gb" else None
        report[tag] = dict(exl=exl(args.controls,args.math,root,tag),
                           native=generation(args.controls,tag,root/"bf16-float-cache",ext))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
