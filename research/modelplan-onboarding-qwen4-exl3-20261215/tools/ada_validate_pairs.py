"""Recompute paired timings from raw Memra requests, independently of ada_ab."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, median


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(root, baseline, inputs, binaries, depth, drafter):
    cases = read(inputs)
    input_hash = hashlib.sha256(inputs.read_bytes()).hexdigest()
    reference, *plain = read(baseline)
    fields = ("name", "kind", "prompt", "tokens", "processed", "stop")
    expected = [tuple(r[k] for k in fields) for r in plain]
    check(len(cases) == len(plain) == 26 and reference["depth"] == 0, baseline)
    counters = None
    ref_meta = json.loads(baseline.with_suffix(".meta.json").read_text())
    check(ref_meta["inputs"] == input_hash, baseline)
    target = ref_meta["manifest"]
    flags = set()
    def arithmetic(config, meta, path):
        if "tf32_override" in config:
            flags.add(config["tf32_override"])
        if "NVIDIA_TF32_OVERRIDE" in meta["settings"]:
            flags.add(meta["settings"]["NVIDIA_TF32_OVERRIDE"])
        check(len(flags) <= 1, f"{path}: mixed TF32 settings")
    arithmetic(reference, ref_meta, baseline)
    results = {k: {"a": [], "b": []} for k in ("decode", "wall", "ttft_ms", "draft_ms", "verify_ms")}
    summary = json.loads((root/"summary.json").read_text())
    for i in range(1, 4):
        for arm, binary in zip("ab", binaries, strict=True):
            path = root/f"p{i}-{arm}.jsonl"
            config, *rows = read(path)
            meta = json.loads(path.with_suffix(".meta.json").read_text())
            check(meta["binary"] == binary and meta["inputs"] == input_hash, path)
            check(target and meta["manifest"] == target, path)
            check(config["depth"] == depth and config["drafter"] == drafter, path)
            for key in ("chunk", "seams", "exl3_trunk_bf16", "tokens_in_vocab", "draft_width"):
                check(config[key] == reference[key], (path, key))
            arithmetic(config, meta, path)
            check(expected == [tuple(r[k] for k in fields) for r in rows], path)
            counts = []
            timed = {}
            for case, row in zip(cases, rows, strict=True):
                name = case["name"]
                check(name == row["name"] and row["prompt"] == len(case["ids"]), (path, name))
                s = row["spec"]
                a, d, n = (s[k] for k in ("accepted", "drafted", "rounds"))
                check(0 <= a <= d and n <= d <= n * depth, (path, name))
                hist = s.get("accept_hist")
                if hist:
                    check(len(hist) == depth + 1 and sum(hist) == n
                          and sum(j*v for j, v in enumerate(hist)) == a, (path, name))
                counts.append((a, d, n))
                if case["kind"] == "speed":
                    check(row["processed"] == len(row["tokens"]) == case["limit"] == 192
                          and row["stop"] is None, (path, name))
                    check(n > 0 and s["round_wall_ms"][-1][0] == 192, (path, name))
                    timed[name] = row
            if counters is None:
                counters = counts
            check(counters == counts and len(timed) == 16 and sorted(timed) == summary["matched"], path)
            for name, r in timed.items():
                if name.endswith("-0"):
                    check(r["tokens"] == timed[name[:-1]+"1"]["tokens"], name)
            speed = list(timed.values())
            results["wall"][arm].append(geometric_mean(192 / r["wall_s"] for r in speed))
            results["decode"][arm].append(geometric_mean(
                191 / (r["wall_s"] - r["spec"]["first_token_ms"] / 1000) for r in speed))
            results["ttft_ms"][arm].append(geometric_mean(r["spec"]["first_token_ms"] for r in speed))
            rounds = sum(r["spec"]["rounds"] for r in speed)
            for key in ("draft_ms", "verify_ms"):
                results[key][arm].append(sum(r["spec"][key] for r in speed) / rounds)
    report = {"depth": depth, "drafter": drafter, "target": target, "inputs": input_hash,
              "binaries": binaries, "requests": len(plain), "timed": len(timed), "pairs": 3,
              "tf32_observed": sorted(flags, key=str),
              "counters": {key: sum(r["spec"][key] for r in speed)
                           for key in ("accepted", "drafted", "rounds")}}
    for key, arms in results.items():
        a, b = arms["a"], arms["b"]
        values = {"median_a": median(a), "median_b": median(b),
                  "median_paired_ratio": median(x/y for x, y in zip(a, b))}
        if key in ("decode", "wall", "ttft_ms"):
            for k, v in values.items():
                check(math.isclose(v, summary[key][k], rel_tol=1e-10), (key, k))
        report[key] = values
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "inputs"):
        p.add_argument(name, type=Path)
    p.add_argument("binaries", nargs=2)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--drafter", default="tether-v4")
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
