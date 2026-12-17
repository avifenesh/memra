"""Paired cold and primed Tether bonus-lookup probe, plus warm K4 admission checks."""
import argparse
from collections import defaultdict
import ctypes
import json
import math
import mmap
import os
from pathlib import Path
import select
import statistics as stats
import struct
import subprocess
import time

from ada_admission import check_widths, read
from ada_tether_inspect import verify


def require(value, message):
    if not value:
        raise ValueError(message)


class Pages:
    """Independent token -> scale/code pages, including straddles; mincore never faults them in."""
    def __init__(self, table):
        self.f = table.open("rb")
        self.length = table.stat().st_size
        n = int.from_bytes(self.f.read(8), "little")
        require(self.length == 20_800_491_544 and n == 21240 and mmap.PAGESIZE == 4096, "table size")
        d = json.loads(self.f.read(n))
        prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
        def vector(name, length):
            t = d[prefix + name]
            require(t["dtype"] == "I64" and t["shape"] == [length], name)
            self.f.seek(8 + n + t["data_offsets"][0])
            return struct.unpack(f"<{length}q", self.f.read(length * 8))
        self.mul = vector("layer_multipliers", 3)
        self.offset = vector("head_offsets", 16)
        self.size = vector("head_vocab_sizes", 16)
        require(self.mul == (23703573157769, 20109073645365, 8052911324071), "multipliers")
        require(sum(self.size) == 160003086 and all(sum(self.size[:i]) == v
                for i, v in enumerate(self.offset)), "head partition")
        self.bases = []
        for i in range(128):
            t = d[prefix + f"shard_{i}.trellis"]
            a, b = t["data_offsets"]
            require(t["dtype"] == "I16" and t["shape"] == [1250028, 65] and
                    b - a == 1250028 * 130 and a == 4376 + i*1250028*130, "shard layout")
            self.bases.append(8+n+a)
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_COPY)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self.vec = (ctypes.c_ubyte * ((self.length + 4095)//4096))()
        self.mincore = ctypes.CDLL(None, use_errno=True).mincore
        self.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self.mincore.restype = ctypes.c_int

    def indices(self, ids):
        hist = [248044, 248044, *ids[-3:]]
        x, y, z = hist[-1], hist[-2], hist[-3]
        if y == 248044:
            z = 248044
        h = ctypes.c_int64(x*self.mul[0] ^ y*self.mul[1]).value
        g = ctypes.c_int64(h ^ z*self.mul[2]).value
        return [(h if i < 8 else g) % n + start for i, (n, start) in
                enumerate(zip(self.size, self.offset, strict=True))]

    def pages(self, case, ref):
        tokens = case["ids"] + ref["tokens"]
        pages = set()
        pos = 1
        for end, _ in ref["spec"]["round_wall_ms"][:ref["spec"]["rounds"]]:
            at = len(case["ids"]) + pos
            for row in self.indices(tokens[at-3:at]):
                shard, local = divmod(row, 1250028)
                start = self.bases[shard] + 130*local
                pages.update([start // 4096, (start+129) // 4096])
            pos = end
        return pages

    def resident(self, pages):
        if self.mincore(self.address, self.length, self.vec):
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(self.vec[x] & 1 for x in pages)

    def evict(self):
        # Only this checkpoint's mapped table. Called between processes with the
        # GPU lock held. No system-wide cache flush and no writes to the model.
        first = (self.bases[0]+4095) & ~4095
        os.posix_fadvise(self.f.fileno(), first, 0, os.POSIX_FADV_DONTNEED)


def panel(cases, plain, rates, q35, trace):
    cases = read(cases)
    refs = {r["name"]: r for r in read(plain)[1:]}
    require(len(cases) == len(refs) == 26 and all(r["kind"] == "speed" for r in cases[10:]), "input suite")
    runs = read(rates)[1:]
    baseline = {(r["name"], "fixed" if r["spec"]["fixed_cost"] is None else "cost4.5"): r
                for r in runs if r["spec"]["fixed_cost"] in (None, 4.5)}
    baseline.update({(r["name"], "q35"): r for r in read(q35)[1:]
                     if not r["spec"]["adaptive"] and math.isclose(r["spec"]["cutoff"], 0.35, abs_tol=1e-6)})
    traces = {r["name"][:-1]: r["inspection"] for r in read(trace)[1:]}
    require(len(traces) == 8 and len(baseline) == 78, "reference panel")
    for c in cases:
        name = c["name"]
        for policy in ("fixed", "cost4.5", "q35"):
            check(c, baseline[name, policy], refs[name], baseline[name, policy], traces, policy, None)
    return cases, refs, baseline, traces


def check(c, row, plain, baseline, traces, policy, prefetch):
    name = c["name"]
    require(all(row[k] == plain[k] for k in ("name", "kind", "prompt", "processed", "stop", "tokens"))
            and len(c["ids"]) == row["prompt"] and row["kind"] == c["kind"] and row["name"] == name, name)
    s, ref = row["spec"], baseline["spec"]
    require(not s["adaptive"] and s.get("fixed_cost") == (4.5 if policy == "cost4.5" else None)
            and math.isclose(s["cutoff"], 0.35 if policy == "q35" else 0, abs_tol=1e-6), "policy")
    require(all(s[k] == ref[k] for k in ("rounds", "drafted", "accepted", "guard_stops",
            "accept_hist", "plain_steps", "block_widths")) and
            [end for end, _ in s["round_wall_ms"]] == [end for end, _ in ref["round_wall_ms"]], name)
    if c["kind"] == "speed":
        require(row["stop"] is None and row["processed"] == len(row["tokens"]) == c["limit"] == 192,
                "incomplete timed row")
        if policy == "q35":
            check_widths(s, 4, 192)
        else:
            verify(traces[name[:-1]], row, 4, s["fixed_cost"])
    if prefetch is not None:
        p = s["bonus_ple"]
        require(p["rounds"] == s["rounds"] > 0 and p["prefetch"] is prefetch and p["gather_ns"] > 0
                and (p["advise_ns"] > 0 if prefetch else p["advise_ns"] == 0), "prefetch engagement")


def schedule(cases, repeat, prefetch):
    unique = cases[10:18]
    require(all(x["ids"] == y["ids"] for x, y in zip(unique, reversed(cases[18:]), strict=True)), "reverse")
    for c in cases[:2]:
        yield "warmup", "fixed", c
    for c in unique if repeat % 2 == 0 else reversed(unique):
        yield "cold", "fixed", c
    for c in cases[10:]:
        yield "warm", "fixed", c
    if not prefetch:
        for c in cases[10:]:
            order = ["fixed", "q35", "cost4.5"]
            shift = repeat % 3
            order = order[shift:] + order[:shift]
            for policy in (order[::-1] if c["name"].endswith("-1") else order):
                yield "admission", policy, c


def process(args, repeat, prefetch, pages, data):
    cases, refs, baseline, traces = data
    prefix = args.out / f"rep{repeat}-{'on' if prefetch else 'off'}"
    plan = list(schedule(cases, repeat, prefetch))
    requests = [dict(c, ple_prefetch=prefetch, cutoff=0.35 if policy == "q35" else 0.0,
                     fixed_cost=4.5 if policy == "cost4.5" else None) for _, policy, c in plan]
    command = [args.binary.resolve(), args.target, "4", "128", "--tether", args.tether]
    payload = [json.dumps(r).encode()+b"\n" for r in requests]
    observed = {}
    for _, policy, c in plan:
        if policy == "fixed" and c["kind"] == "speed":
            observed[c["name"]] = pages.pages(c, baseline[c["name"], policy])
    union = set.union(*observed.values())
    pages.evict()
    resident = pages.resident(union)
    require(resident <= 0.01*len(union), f"table still hot: {resident}/{len(union)}")
    with prefix.with_suffix(".input.jsonl").open("xb") as f:
        f.writelines(payload)
    with prefix.with_suffix(".log").open("xb") as log, prefix.with_suffix(".jsonl").open("xb") as out, \
            prefix.with_suffix(".pages.jsonl").open("x") as audit:
        def record(**obj):
            print(json.dumps(obj, separators=(",", ":")), file=audit, flush=True)
        record(start_ns=time.time_ns(), relevant_pages=len(union), resident_after_evict=resident,
               command=list(map(str, command)))
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        try:
            def receive():
                require(select.select([proc.stdout], [], [], 240)[0], "engine timeout")
                line = proc.stdout.readline()
                out.write(line)
                out.flush()
                require(line.endswith(b"\n"), f"short output: {prefix}")
                return json.loads(line)
            cfg = receive()
            require(cfg["kind"] == "config" and cfg["depth"] == 4 and cfg["chunk"] == 128
                    and cfg["drafter"] == "tether-v4" and cfg["mtp_loaded"] is False
                    and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0" and cfg["tf32_override"] is None
                    and cfg["exl3_trunk_bf16"] and cfg["tokens_in_vocab"] == 248077 and cfg["draft_width"] == 248320
                    and cfg["target_pool_bytes"]["used"] == 20291052168
                    and cfg["loaded_pool_bytes"]["used"] == 21078181128, "config or residency mismatch")
            for (phase, policy, c), request in zip(plan, payload, strict=True):
                name = c["name"]
                sample = observed[name] if phase in ("warm", "cold") else None
                before = pages.resident(sample) if sample else None
                start = time.time_ns()
                require(proc.stdin.write(request) == len(request), "partial input")
                proc.stdin.flush()
                r = receive()
                end = time.time_ns()
                after = pages.resident(sample) if sample else None
                record(name=name, phase=phase, policy=policy, prefetch=prefetch, start_ns=start, end_ns=end,
                       pages=len(sample) if sample else None, resident_before=before, resident_after=after)
                check(c, r, refs[name], baseline[name, policy], traces, policy, prefetch)
                if sample:
                    require(after >= 0.995*len(sample), "missing expected bonus pages")
                    require(before >= 0.995*len(sample) if phase == "warm" else before < 0.35*len(sample),
                            (name, phase, before, len(sample)))
            proc.stdin.close()
            require(proc.wait(timeout=60) == 0 and not proc.stdout.read(), "extra data or nonzero exit")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)
    return summarize(prefix)


def summarize(prefix):
    cfg, *rows = read(prefix.with_suffix(".jsonl"))
    meta, *audit = read(prefix.with_suffix(".pages.jsonl"))
    groups = defaultdict(list)
    for row, frame in zip(rows, audit, strict=True):
        require(row["name"] == frame["name"], "unmatched timestamps")
        if frame["phase"] != "warmup":
            groups[frame["phase"] + "/" + frame["policy"]].append(row)
    summary = {}
    for label, group in groups.items():
        require(len(group) == (8 if label.startswith("cold") else 16), label)
        def total(key):
            return sum(r["spec"][key] for r in group)
        n = total("rounds")
        def elapsed(r):
            return r["wall_s"] - r["spec"]["first_token_ms"]/1000
        summary[label] = dict(decode=stats.geometric_mean(191/elapsed(r) for r in group),
                              wall=stats.geometric_mean(192/r["wall_s"] for r in group),
                              ttft_ms=stats.median(r["spec"]["first_token_ms"] for r in group),
                              rounds=n, verified=total("drafted"), accepted=total("accepted"),
                              draft_ms=total("draft_ms")/n, verify_ms=total("verify_ms")/n,
                              **{key: sum(r["spec"]["bonus_ple"][key] for r in group)/n
                                 for key in ("gather_ns", "advise_ns")})
    return summary


def decide(series):
    decision = {}
    for key, a, b in (("cold", ("off", "cold/fixed"), ("on", "cold/fixed")),
                      ("warm", ("off", "warm/fixed"), ("on", "warm/fixed")),
                      ("q35", ("off", "admission/fixed"), ("off", "admission/q35")),
                      ("cost4.5", ("off", "admission/fixed"), ("off", "admission/cost4.5"))):
        x, y = [[rep[arm][label]["decode"] for rep in series] for arm, label in (a, b)]
        spread = [(max(v) - min(v))/stats.median(v) for v in (x, y)]
        gains = [right/left - 1 for left, right in zip(x, y, strict=True)]
        reasons = []
        if max(spread) > 0.005:
            reasons.append("within-arm spread above 0.5%")
        if abs(stats.median(gains)) <= 2*math.hypot(*spread):
            reasons.append("gain within twice pooled spread")
        decision[key] = dict(spreads=spread, paired_gains=gains, reason=reasons)
    return decision


def main():
    p = argparse.ArgumentParser()
    for arg in ("binary", "target", "tether", "cases", "plain", "rates", "q35", "trace", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    data = panel(a.cases, a.plain, a.rates, a.q35, a.trace)
    pages = Pages(a.target / "ngram_embedding.safetensors")
    series = []
    for rep in range(5):
        measurements = {}
        for prefetch in ([False, True] if rep % 2 == 0 else [True, False]):
            label = "on" if prefetch else "off"
            measurements[label] = process(a, rep, prefetch, pages, data)
            print(rep, label, json.dumps(measurements[label]), flush=True)
        series.append(measurements)
        if rep == 2:
            decision = decide(series)
            (a.out / "escalation.json").write_text(json.dumps(decision, indent=2)+"\n")
            if not any(x["reason"] for x in decision.values()):
                break
    report = dict(repetitions=len(series), arms=series, decision=decide(series))
    with (a.out / "summary.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
