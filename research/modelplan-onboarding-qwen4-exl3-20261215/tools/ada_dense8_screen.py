"""One bounded, fresh-process Ada screen. A timing here is diagnostic, not a speed verdict."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
from ada_admission import check_widths, read
from ada_bench import choices, content, panel, score
from ada_float_probe import V, check, pack, prefixes, sha, write
from tokenizers import Tokenizer

SEAMS = "kvq,idxq=q8,trunkw8=0,graph=0"
DEPTH = {"none": 0, "mtp": 3, "tether-v4": 4}
SOURCE = 2_818_048_000
FREED = SOURCE - SOURCE // 64 * 34 - 160 * 256
PATTERN = [(t, keep) for t in range(2, 10) for keep in range(1, t + 1)] + [(2, 2)]


def resident(x, *, empty=False):
    check(
        (x["slabs"], x["windows"], x["bf16_bytes"], x["freed_bytes"], x["lazy_bytes"])
        == (160, 310, SOURCE, FREED, 0),
        "wrong dense coverage or a lazy twin",
    )
    counts = x["packed_windows"]
    check(len(counts) == 63 and all(type(n) is int and n >= 0 for n in counts), "dispatch widths")
    check(type(x["rebuilt_windows"]) is int and x["rebuilt_windows"] >= 0, "rebuilt windows")
    calls = x["packed_calls"]
    check(type(calls) is int and 0 <= calls <= sum(counts) <= 4 * calls, "dispatch counts")
    if empty:
        check(calls == x["rebuilt_windows"] == 0, "dirty launch counters")
    return counts


def saved(before, after):
    check(0 < after < before and before - after >= FREED * 0.98, "live pool did not shrink as expected")
    return before - after


def header(text, binary, seams):
    check(f"binary_sha256={sha(binary)}" in text and "ngram_mapped=true" in text, "wrong binary or PLE")
    check("kv_quant=q8_0/q8_0\tidxq=q8" in text and f"seams_env={seams}\n" in text, "cache")
    resident(field(text, "dense_w8"), empty=True)
    pair = re.findall(r"^# dense_pool_bytes=(\d+),(\d+)$", text, re.MULTILINE)
    check(len(pair) == 1, "missing pool")
    return saved(*map(int, pair[0]))


def field(text, name):
    match = re.findall(r"^# " + name + r"=(\{.*\})$", text, re.MULTILINE)
    check(len(match) == 1, f"missing or repeated {name}")
    return json.loads(match[0])


def rewind(text, binary, mt):
    delta = header(text, binary, f"{SEAMS},gdnmt={mt}")
    check("pattern=45 rounds, 166 rows, prompt_len=10" in text, "replay geometry")
    check("rows=166\tmismatched=0\tfirst_bad_row=-1\tfirst_bad_round=-1\tpass=true" in text, "rewind")
    records = [x.split("\t") for x in text.splitlines() if x[:1].isdigit()]
    expected = [(i, w, k) for i, (w, k) in enumerate(PATTERN) for _ in range(k)]
    check(len(records) == len(expected) == 166, "rewind row count")
    for n, (actual, want) in enumerate(zip(records, expected, strict=True)):
        check(actual == [*map(str, want), str(n), "true"], f"row {n}")
    plain = resident(field(text, "dense_plain"))
    spec = resident(field(text, "dense_dispatch"))
    check(plain[0] > 0 and sum(spec[1:9]) > 0, "single-step or wide kernels not exercised")
    return {"rows": len(records), "pool_saved": delta, "plain": plain[:10], "spec": spec[:10]}


def run(folder, name, command, *, data=None, seams=SEAMS, generate=False):
    cfg = dict(os.environ, MEMRA_Q4E_PREFILL_CHUNK="128", MEMRA_Q4E_SEAMS=seams)
    if generate:
        cfg["MEMRA_Q4E_EXL3_TRUNK"] = "bf16"
    print("starting", name, flush=True)
    path = folder / (name + (".jsonl" if generate else ".log"))
    if data is not None:
        source = folder / f"{name}.input.jsonl"
        with source.open("x") as f:
            for item in data:
                write(f, item)
        data = source.read_bytes()
    meta = {"start_ns": time.time_ns(), "command": list(map(str, command)), "binary": sha(command[0]),
            "seams": seams, "input": sha(source) if data is not None else None}
    with (folder / f"{name}.launch.jsonl").open("x") as record, path.open("xb") as out, (
        folder / f"{name}.stderr"
    ).open("xb") as log:
        write(record, meta)
        result = subprocess.run(command, env=cfg, input=data, stdout=out, stderr=log, check=False)
        write(record, {"end_ns": time.time_ns(), "status": result.returncode, "output": sha(path)})
        result.check_returncode()
    return path


def workload(root):
    warm = read(root / "warmed/speed.jsonl")
    history = read(root / "integrated-v1/cross-1/inputs.jsonl")
    edge = read(root / "edges-v2/test.jsonl")
    maths = read(root / "math1024/math.jsonl")
    long = read(root / "inputs/short-retrieval.jsonl")
    check(len(warm) == 26 and len(history) == 24 and history[:10] == warm[:10], "timed panels")
    check(warm[:2] == maths[:2] == long[:2] and len(maths) == 42 and len(long) == 4, "quality")
    check([len(r["ids"]) for r in long[2:]] == [3049, 14549] and len(edge) == 18, "edges")
    cases = {}
    for path in ("inputs", "math1024"):
        cases.update({c["name"]: c for c in json.loads((root / path / "cases.json").read_bytes())})
    for c in maths[2:] + long[2:]:
        key = cases[c["name"]]
        check(c["ids"] == key["ids"] and c["limit"] == key["limit"] and key["answer"], c["name"])
    requests = warm[:2] + edge + warm[2:] + history[10:] + maths[2:] + long[2:]
    check(len({c["name"] for c in requests}) == len(requests) == 100, "request coverage")
    return requests, cases


def validate(cfg, rows, requests, mode, control=None):
    k = DEPTH[mode]
    check(
        cfg["kind"] == "config" and cfg["chunk"] == 128 and cfg["depth"] == k
        and cfg["drafter"] == mode and cfg["mtp_loaded"] is (mode == "mtp")
        and cfg["exl3_trunk_bf16"] and cfg["tf32_override"] is None and not cfg["mtp_defer"]
        and cfg["seams"] == SEAMS and cfg["tokens_in_vocab"] == 248077 and cfg["draft_width"] == V,
        "generation configuration",
    )
    resident(cfg["dense_w8"], empty=True)
    delta = saved(cfg["before_w8_pool_bytes"]["used"], cfg["target_pool_bytes"]["used"])
    extra = cfg["loaded_pool_bytes"]["used"] - cfg["target_pool_bytes"]["used"]
    check(extra == (787_128_960 if mode == "tether-v4" else 0), "unexpected draft residency")
    check(len(rows) == len(requests) == 100, "response count")
    if k:
        check(control is not None and len(control) == len(rows), "missing same-arithmetic control")
    widths = [0] * 63
    rebuilt = 0
    for idx, (r, q) in enumerate(zip(rows, requests, strict=True)):
        name = q["name"]
        check(r["name"] == name and r["kind"] == q["kind"] and r["prompt"] == len(q["ids"])
              and r["capacity"] == len(q["ids"]) + q["limit"] + k + 4, name)
        ids = r["tokens"]
        check(all(0 <= x < 248077 and x not in (248044, 248046) for x in ids), "invalid or leaked stop")
        check(0 < r["processed"] == len(ids) + int(r["stop"] is not None) <= q["limit"]
              and ((r["stop"] is None and r["processed"] == q["limit"]) or r["stop"] == len(ids)), name)
        if name == "stop":
            check(r["stop"] == 1 and ids == [22], "stop gate")
        if k:
            ref = control[idx]
            check(all(ref[a] == r[a] for a in ("name", "prompt", "tokens", "stop", "processed")),
                  f"{mode}: {name} differs from W8 single-step")
            s = r["spec"]
            check(math.isclose(s["cutoff"], 0.35, abs_tol=1e-6) and not s["adaptive"]
                  and s["fixed_cost"] is None, "admission")
            if q["kind"] in ("speed", "suite") and r["stop"] is None:
                check(sum(s["accept_hist"]) == s["rounds"] and len(s["accept_hist"]) == k + 1
                      and sum(i * n for i, n in enumerate(s["accept_hist"])) == s["accepted"]
                      and 0 <= s["accepted"] <= s["drafted"] <= k * s["rounds"]
                      and s["round_wall_ms"][-1][0] == r["processed"], f"{name} acceptance")
                if mode == "tether-v4":
                    check_widths(s, k, q["limit"])
        else:
            check(r["spec"] is None and len(r["token_times_s"]) == r["processed"], "plain")
        counts = resident(r["dense_w8"])
        widths = [a + b for a, b in zip(widths, counts, strict=True)]
        rebuilt += r["dense_w8"]["rebuilt_windows"]
        if not k and r["processed"] > 1:
            check(counts[0] > 0, f"{name} did not run packed decode")
    check(rebuilt > 0 and (sum(widths[1:k+1]) if k else widths[0]) > 0, "no measured dispatch")
    return {"pool_saved": delta, "draft_bytes": extra, "rows": len(rows), "packed": widths, "rebuilt": rebuilt}


def quality(dest, rows, cases, tokenizer):
    results = []
    for r in rows:
        if r["kind"] not in ("quality", "long"):
            continue
        c = cases[r["name"]]
        text = tokenizer.decode(r["tokens"], skip_special_tokens=False)
        item = dict(name=r["name"], correct=score(c, text), processed=r["processed"], stop=r["stop"],
                    **content(c, text))
        if r["kind"] == "quality":
            vals = re.findall(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text)
            item["numeric"] = bool(vals) and Decimal(vals[-1].replace(",", "")) == Decimal(c["answer"])
        results.append(item)
    with (dest / "tasks.jsonl").open("x") as f:
        for result in results:
            write(f, result)
    check(len(results) == 42 and sum("numeric" in r for r in results) == 40, "task coverage")
    return {
        "math_strict": sum(r["correct"] for r in results if "numeric" in r),
        "math_numeric": sum(r.get("numeric", False) for r in results),
        "long_strict": sum(r["correct"] for r in results if "retrieved" in r),
        "retrieved": sum(r.get("retrieved", False) for r in results),
    }


def fidelity(root, dest, gate, opts):
    seqs, order = prefixes(root)
    source, raw = dest / "panel-input.bin", dest / "scores.f32"
    with source.open("xb") as f:
        f.write(pack(seqs))
    command = [*opts, "--label", "panel-w8", "--panel-extend", source, raw]
    log = run(dest, "panel-w8", command).read_text()
    delta = header(log, gate, SEAMS)
    dispatch = field(log, "dense_dispatch")
    check(sum(resident(dispatch)) > 0 and dispatch["rebuilt_windows"] > 0, "panel engagement")
    check("panel-done\tn=421\tchunk=128\treused=741888\t" in log and raw.stat().st_size == 421*V*4,
          "logit coverage")
    scores = np.memmap(raw, dtype="<f4", mode="r").reshape(421, V)
    check(all(np.isfinite(row).all() for row in scores), "masked logits")
    check(all(scores[121 + i].tobytes() == row.tobytes() for i, row in zip(order, scores[409:], strict=True)),
          "fresh and extended panel differ")
    with (dest / "audit.jsonl").open("x") as audit:
        for i, (ids, row) in enumerate(zip(seqs, scores, strict=True)):
            write(audit, {"index": i, "length": len(ids), "top": int(row.argmax()),
                          "ids_sha256": hashlib.sha256(np.asarray(ids, "<u4").tobytes()).hexdigest(),
                          "sha256": hashlib.sha256(row.tobytes()).hexdigest()})
    args = argparse.Namespace(inputs=root / "inputs", choice_dump=None, dump=None)
    metadata = {"kind": "config", "binary": sha(gate), "pool_saved": delta, "sha256": sha(raw),
                "input": sha(source), "seams": SEAMS, "fresh_indices": order, "reused_tokens": 741888}
    summary = {}

    class Reader:
        def __init__(self, start):
            self.idx = start

        def request(self, case, logits):
            idx = self.idx
            check(logits and seqs[idx] == case["ids"], f"wrong scored row {idx}")
            self.idx += 1
            return scores[idx]

    for label, fn, first, count in (("choice", choices, 1, 120), ("panel", panel, 121, 288)):
        records = []
        reader = Reader(first)
        fn(args, reader, records.append)
        check(reader.idx == first + count and len(records) == count and all(r["kind"] == label for r in records), label)
        with (dest / f"{label}.jsonl").open("x") as stream:
            write(stream, metadata)
            for row in records:
                write(stream, row)
            write(stream, {"kind": "complete"})
        if label == "choice":
            summary["correct"] = sum(x["correct"] for x in records)
        else:
            summary["top1"] = sum(x["top1"] for x in records)
            summary["kl_tail"] = math.fsum(x["kl_tail"] for x in records)/count
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dest", "bin", "model", "tether"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    root, dest = Path.cwd(), args.dest
    check(os.environ.get("DENSE_SCREEN_LOCK") == "1" and __debug__, "use the GPU-lock wrapper")
    check(not any(k.startswith("MEMRA_Q4E_") or k == "NVIDIA_TF32_OVERRIDE" for k in os.environ),
          "inherited arithmetic settings")
    requests, cases = workload(root)
    gate = (args.bin / "qwen4exp_real_gate").resolve()
    runner = (args.bin / "qwen4exp_ids").resolve()
    replay = dest / "replay"
    replay.mkdir()
    pattern = replay / "pattern.csv"
    pattern.write_text("".join(f"{w},{k}\n" for w, k in PATTERN))
    opts = [gate, args.model, replay, "--diet-at-load", "--ngram-mapped", "--exl3-trunk-bf16",
            "--exl3-dense-w8"]
    with (dest / "summary.jsonl").open("x") as out:
        for mt in (1, 0):
            label = f"w8-mt{mt}"
            run(dest, label, [*opts, "--label", label, "--goldens", "integrated-v1/ada-goldens",
                              "--rewind-bit-replay", pattern, "--spec-k", "8"], seams=f"{SEAMS},gdnmt={mt}")
            text = (replay / f"rewind-bit-replay-{label}.tsv").read_text()
            write(out, dict(stage=label, **rewind(text, gate, mt)))
        control = None
        for mode, depth in DEPTH.items():
            data = [dict(r, cutoff=0.35 if depth else 0.0) for r in requests]
            command = [runner, args.model, str(depth), "128"]
            if mode == "tether-v4":
                command.extend(["--tether", args.tether])
            command.append("--exl3-dense-w8")
            cfg, *rows = read(run(dest, mode, command, data=data, generate=True))
            write(out, dict(stage=mode, **validate(cfg, rows, data, mode, control)))
            if not depth:
                control = rows
                tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
                write(out, dict(stage="tasks", **quality(dest, rows, cases, tok)))
        write(out, dict(stage="fidelity", **fidelity(root, dest, gate, opts)))
        write(out, {"stage": "complete"})


if __name__ == "__main__":
    main()
