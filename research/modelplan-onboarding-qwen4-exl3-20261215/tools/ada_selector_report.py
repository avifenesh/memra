"""Reconcile Tether's plain-path choices with fixed and variable verification."""
from collections import Counter, defaultdict
import hashlib
from math import exp, log
from pathlib import Path
from random import Random
from statistics import geometric_mean, mean
import sys

from ada_tether_inspect import inspect, read, verify


def paired(rows, base, elapsed):
    # Each prompt occurs twice in reverse order. The sampling unit is a
    # distinct prompt, never a round, individual token, or repetition.
    pairs = defaultdict(list)
    for a, b in zip(rows, base, strict=True):
        assert a["name"] == b["name"]
        pairs[a["name"].rsplit("-", 1)[0]].append(log(elapsed(b) / elapsed(a)))
    assert len(pairs) == 8 and all(len(p) == 2 for p in pairs.values())
    ratios = [mean(v) for v in pairs.values()]
    rng = Random(1215)
    draws = sorted(sum(rng.choices(ratios, k=8)) / 8 for _ in range(20000))
    return [round(100 * (exp(x) - 1), 3) for x in (mean(ratios), draws[499], draws[19499])]


def report_rates(actual):
    def decode(r):
        return r["wall_s"] - r["spec"]["first_token_ms"] / 1000

    groups = defaultdict(list)
    for r in actual:
        if r["kind"] == "speed":
            groups[r["spec"]["fixed_cost"]].append(r)
    print("cost decode wall rounds computed verified accepted draft_ms verify_ms rewind_ms")
    for cost in (None, 4.5, 9.0):
        rows = groups[cost]
        assert len(rows) == 16
        def total(k):
            return sum(r["spec"][k] for r in rows)
        rounds = total("rounds")
        computed = sum(n for r in rows for n, _ in r["spec"]["block_widths"])
        assert total("replay_ms") == total("draft_prefill_ms") == 0
        assert total("draft_ms") == total("chain_ms")
        print(cost, round(geometric_mean(191 / decode(r) for r in rows), 3),
              round(geometric_mean(192 / r["wall_s"] for r in rows), 3),
              rounds, computed, total("drafted"), total("accepted"),
              *(round(total(k) / rounds, 4) for k in ("chain_ms", "verify_ms", "rewind_ms")))
        if cost:
            print("paired gain % [estimate, 95% lower, upper]:",
                  "decode", paired(rows, groups[None], decode),
                  "wall", paired(rows, groups[None], lambda r: r["wall_s"]))


def replay_fixed(baseline, by_name, by_case, actual):
    print("depth slot reached top16 unary selected rescues losses (unique prompts)")
    fixed = {r["name"]: r for r in actual if r["spec"]["fixed_cost"] is None}
    for k in (2, 3, 4):
        cfg, *rows = read(baseline / f"speed-k{k}.jsonl")
        assert cfg["drafter"] == "tether-v4" and cfg["depth"] == k
        assert len(rows) == len(by_name) == 26 and set(by_name) == {r["name"] for r in rows}
        slots = [Counter() for _ in range(k)]
        boundaries = 0
        for row in rows:
            name, s = row["name"], row["spec"]
            assert all(row[key] == by_name[name][key] for key in ("tokens", "stop", "processed", "prompt", "kind"))
            if k == 4:
                f = fixed[name]["spec"]
                assert all(s[key] == f[key] for key in ("drafted", "accepted", "rounds", "accept_hist", "plain_steps"))
                assert [n for n, _ in s["round_wall_ms"]] == [n for n, _ in f["round_wall_ms"]]
            if row["kind"] != "speed":
                continue
            trace = by_case[name[:-1]]
            pos, hist, drafted = 1, [0] * (k + 1), 0
            assert len(s["round_wall_ms"]) == s["rounds"] + s["plain_steps"]
            for end, _ in s["round_wall_ms"][:s["rounds"]]:
                item = trace[pos - 1]
                n = min(k, len(row["tokens"]) - pos - 1)
                assert n > 0
                drafted += n
                accepted = 0
                for j in range(n):
                    ids = item["candidates"][16*j:16*j+16]
                    truth, pick = row["tokens"][pos + j], item["path"][j]
                    if name.endswith("-0"):
                        slots[j].update(dict(reached=1, top16=truth in ids, unary=truth == ids[0],
                                             selected=truth == pick, rescued=ids[0] != truth == pick,
                                             lost=ids[0] == truth != pick))
                    if truth != pick:
                        break
                    accepted += 1
                assert end == pos + 1 + accepted, (k, name, pos, end, accepted)
                hist[accepted] += 1
                boundaries += 1
                pos = end
            assert len(row["tokens"]) - pos == s["plain_steps"] in (0, 1)
            assert hist == s["accept_hist"] and drafted == s["drafted"]
            assert sum(i * x for i, x in enumerate(hist)) == s["accepted"]
        for j, c in enumerate(slots, 1):
            print(k, j, *(c[key] for key in ("reached", "top16", "unary", "selected", "rescued", "lost")))
        print("matched round boundaries, both orders:", boundaries)


def summarize(root, baseline=None):
    cfg, *trace = read(root/"inspect.jsonl")
    control, *plain = read(root/"plain.jsonl")
    other, *actual = read(root/"rates.jsonl")
    assert control["depth"] == 0 and cfg["depth"] == other["depth"] == 4
    assert len(trace) == 8 and len(plain) == 26 and len(actual) == 78
    assert hashlib.sha256((root/"plain.input.jsonl").read_bytes()).hexdigest() == (
        "9c44767ad04d6d5b7112fea51b4ac179d80488221b4335efebe4b74a7065ac0d")
    for settings in (control, cfg, other):
        assert settings["tf32_override"] is None and settings["exl3_trunk_bf16"]
        assert settings["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0"
        assert settings["target_pool_bytes"]["used"] == 20291052168
        assert settings["loaded_pool_bytes"]["used"] == 20291052168 + (787128960 if settings["depth"] else 0)
    by_name = {r["name"]: r for r in plain}
    by_case = {r["name"][:-1]: r["inspection"] for r in trace}
    assert len(by_case) == 8
    first, fitted = Counter(), Counter()
    table = [[0, 0, 0.] for _ in range(10)]
    print("case anchors covered unary selected rescues losses")
    for row in trace:
        assert row["tokens"] == by_name[row["name"]]["tokens"]
        data = inspect(row, 4)
        first.update(data)
        print(row["name"], *(data[x] for x in ("anchors","top16","unary","selected","rescued","lost")))
        for i, item in enumerate(row["inspection"],1):
            p = item["q"][0]
            bucket = table[min(9, int(p*10))]
            bucket[0] += 1
            bucket[1] += item["path"][0] == row["tokens"][i]
            bucket[2] += p
    assert first["anchors"] == 8*191
    print("all anchors:", first["anchors"], "absent", first["anchors"]-first["top16"],
          "in set but missed", first["top16"]-first["selected"],
          "net selector gains", first["rescued"]-first["lost"])
    print("bucket N mean_confidence observed_first_slot_accuracy")
    for i,(count,hits,confidence) in enumerate(table):
        if count:
            print(i, count, round(confidence/count,4), round(hits/count,4))
    for row in actual:
        assert all(row[k] == by_name[row["name"]][k] for k in ("tokens","stop","processed","prompt"))
        if row["kind"] != "speed":
            continue
        spec = row["spec"]
        cost = spec["fixed_cost"]
        assert cost in (None,4.5,9.0)
        verify(by_case[row["name"][:-1]], row, 4, cost)
        fitted[cost] += 1
    assert fitted == {None:16,4.5:16,9.0:16}
    report_rates(actual)
    if baseline:
        replay_fixed(baseline, by_name, by_case, actual)
    # Use only pass zero. The second pass repeats the same prompt/trajectory.
    # Compare selectors on identical anchors, using a fresh anchor after each
    # mismatch. A later slot is eligible only after every earlier slot hit.
    for mode in ("unary", "selected", "coverage"):
        counts = Counter()
        for r in trace:
            pos = 1
            while len(r["tokens"])-pos >= 2:
                item = r["inspection"][pos-1]
                n = min(4, len(r["tokens"])-pos-1)
                accepted = 0
                for j in range(n):
                    ids = item["candidates"][16*j:16*(j+1)]
                    eligible = {"unary":ids[:1], "selected":item["path"][j:j+1], "coverage":ids}[mode]
                    if r["tokens"][pos+j] not in eligible:
                        break
                    accepted += 1
                pos += 1 + accepted
                counts[accepted] += 1
        rounds = sum(counts.values())
        print(mode, "simulated K4 rounds", rounds, "tokens/round",
              round(1+sum(i*n for i,n in counts.items())/rounds,4))


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
