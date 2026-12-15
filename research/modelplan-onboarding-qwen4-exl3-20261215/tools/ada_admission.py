"""Interleave fixed and confidence-gated fresh requests on one leased GPU."""
import argparse
from collections import Counter, defaultdict
import json
from math import isclose
from statistics import geometric_mean
from pathlib import Path
import subprocess


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check_widths(spec, k, limit):
    """Reconcile parallel work, verified prefixes and retained rows."""
    pos, cap, cuts, drafted, computed = 1, k, 0, 0, 0
    counts = Counter()
    widths = spec["block_widths"]
    assert len(widths) == spec["rounds"]
    assert len(spec["round_wall_ms"]) == len(widths) + spec["plain_steps"]
    for (proposed, kept), (end, _) in zip(widths, spec["round_wall_ms"]):
        assert proposed == min(cap, limit - pos - 1) and 1 <= kept <= proposed
        accepted = end - pos - 1
        assert 0 <= accepted <= kept
        counts[accepted] += 1
        if spec["adaptive"]:
            cap = min(k, accepted + 1)
        cuts += kept < proposed
        drafted += kept
        computed += proposed
        pos = end
    assert cuts == spec["guard_stops"] and (spec["cutoff"] or not cuts)
    assert pos + spec["plain_steps"] == limit and spec["plain_steps"] in (0, 1)
    assert drafted == spec["drafted"] and sum(i * n for i, n in counts.items()) == spec["accepted"]
    assert [counts[i] for i in range(k + 1)] == spec["accept_hist"]
    return computed


def campaign(a, name, cases, control, k, extra, policies):
    # Reverse the order for the second pass through the same eight prompts.
    plan = [(case, tag, adapt, cutoff) for case in cases
            for tag, adapt, cutoff in (policies[::-1] if case["name"].endswith("-1") else policies)]
    inp = a.out / f"{name}.input.jsonl"
    raw = a.out / f"{name}.jsonl"
    if not a.recheck:
        with inp.open("x") as f:
            for case, _, adapt, cutoff in plan:
                print(json.dumps(dict(case, adaptive=adapt, cutoff=cutoff)), file=f)
        with inp.open() as data, raw.open("x") as out, (a.out / f"{name}.log").open("x") as log:
            subprocess.run([a.binary.resolve(), a.model, str(k), "128", *extra],
                           stdin=data, stdout=out, stderr=log, check=True)
    cfg, *rows = read(raw)
    assert cfg["depth"] == k and cfg["chunk"] == 128 and cfg["tf32_override"] is None
    assert cfg["exl3_trunk_bf16"] and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0"
    assert cfg["mtp_defer"] == ("--mtp-defer" in extra)
    block = "--tether" in extra
    assert cfg["drafter"] == ("tether-v4" if block else "mtp" if k else "none")
    timed = defaultdict(list)
    for row, (case, tag, adapt, cutoff), request in zip(rows, plan, read(inp), strict=True):
        assert request == dict(case, adaptive=adapt, cutoff=cutoff)
        assert row["name"] == case["name"] and row["kind"] == case["kind"]
        assert row["prompt"] == len(case["ids"])
        if control is not None:
            ref = control[row["name"]]
            for key in ("tokens", "processed", "stop", "prompt"):
                assert row[key] == ref[key], (name, tag, row["name"], key)
        if not k:
            continue
        s = row["spec"]
        assert s["adaptive"] == adapt and isclose(s["cutoff"], cutoff, abs_tol=1e-6)
        if row["kind"] != "speed":
            continue
        assert row["processed"] == len(row["tokens"]) == case["limit"] == 192 and row["stop"] is None
        assert sum(s["accept_hist"]) == s["rounds"]
        assert sum(i * n for i, n in enumerate(s["accept_hist"])) == s["accepted"] <= s["drafted"]
        computed = check_widths(s, k, 192) if block else None
        timed[tag].append((row, computed))
    if not k:
        return {r["name"]: r for r in rows}
    for tag, group in timed.items():
        assert len(group) == 16
        answers = {r["name"]: r["tokens"] for r, _ in group}
        assert sum(answers[n] == answers[n[:-1] + "1"] for n in answers if n.endswith("-0")) == 8
        def total(key):
            return sum(r["spec"][key] for r, _ in group)
        decode = geometric_mean(191 / (r["wall_s"] - r["spec"]["first_token_ms"] / 1000) for r, _ in group)
        wall = geometric_mean(192 / r["wall_s"] for r, _ in group)
        rounds = total("rounds")
        print(name, tag, f"{decode:.3f}", f"{wall:.3f}", rounds,
              sum(c for _, c in group) if block else "-", total("drafted"), total("accepted"),
              total("guard_stops"), total("zero_draft_rounds"), f"{total('verify_ms')/rounds:.4f}",
              f"{total('rewind_ms')/rounds:.4f}", f"{total('chain_ms')/rounds:.4f}",
              f"{total('replay_ms')/rounds:.4f}", sep="\t", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "tether", "inputs", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--recheck", action="store_true")
    a = p.parse_args()
    cases = read(a.inputs)
    assert len({c["name"] for c in cases}) == len(cases) == 26
    fixed = [("fixed", False, 0.0)]
    policies = fixed + [("adaptive", True, 0.0), ("q15", False, 0.15),
                        ("q35", False, 0.35), ("adaptive-q15", True, 0.15)]
    print("arm\tpolicy\tdecode\twall\trounds\tproposed\tverified\taccepted\tcuts\tzero\tverify_ms_per_round\trewind_dispatch_ms_per_round\tchain_ms_per_round\treplay_ms_per_round")
    plain = campaign(a, "plain", cases, None, 0, [], fixed)
    for k in (2, 3, 4):
        campaign(a, f"tether{k}", cases, plain, k, ["--tether", a.tether], policies)
    for k in (2, 3):
        campaign(a, f"mtp{k}", cases, plain, k, [], policies)
    campaign(a, "defer2", cases, plain, 2, ["--mtp-defer"], fixed + [policies[2]])
