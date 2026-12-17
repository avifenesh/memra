"""Rebuild the historical-suite comparison from plain ID streams and commit boundaries."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean, mean
import sys


def load(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def rounds(row, depth, mtp):
    s = row["spec"]
    ends = [1] + [end for end, _ in s["round_wall_ms"]]
    assert len(ends) == 1 + s["rounds"] + s["plain_steps"]
    assert ends[-1] == row["processed"] == len(row["tokens"]) and row["stop"] is None
    assert s["plain_steps"] in (0, 1) and (not s["plain_steps"] or ends[-2] + 1 == ends[-1])
    accepted = [end - pos - 1 for pos, end in zip(ends, ends[1:])][:s["rounds"]]
    # MTP can exhaust the budget on the last accepted proposal, without a bonus.
    extra = s["accepted"] - sum(accepted)
    assert extra in (0, 1) and (not extra or (mtp and not s["plain_steps"]))
    accepted[-1] += extra
    assert all(0 <= a <= depth for a in accepted)
    assert [accepted.count(i) for i in range(depth + 1)] == s["accept_hist"]
    assert sum(accepted) == s["accepted"] <= s["drafted"] <= depth * s["rounds"]
    if not mtp:
        assert s["drafted"] == sum(min(depth, row["processed"] - p - 1) for p in ends[:s["rounds"]])
    return dict(zip(ends[:s["rounds"]], accepted, strict=True)), extra


def measure(root, suite):
    inp = root / "inputs.jsonl"
    assert sha256(inp.read_bytes()).hexdigest() == "19c302214e93237703436a4e3293234a323dd000d7191aa6ee0e9a284ed7d0d2"
    assert sha256(suite.read_bytes()).hexdigest() == "7bd85a51e0cb2f6c22705510c21d922b51101cda93053a18e8e150d2f82930b8"
    requests = load(inp)
    config, *plain = load(root / "plain.jsonl")
    assert len(requests) == len(plain) == 24 and config["depth"] == 0 and config["drafter"] == "none"
    assert config["tf32_override"] is None and config["exl3_trunk_bf16"] and config["chunk"] == 128
    assert config["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0"
    assert config["target_pool_bytes"]["used"] == config["loaded_pool_bytes"]["used"] == 20291052168
    historical = json.loads(suite.read_bytes())
    domains = {}
    for case in historical["cases"]:
        for j, _ in enumerate(case.get("user_turns", [None]), 1):
            name = case["id"] + (f"_t{j}" if "user_turns" in case else "")
            domains[name] = case["domain"]
    assert [r["kind"] for r in requests] == ["warm"] * 10 + ["suite"] * 14
    assert [r["name"] for r in requests[10:]] == list(domains)
    for request, row in zip(requests, plain, strict=True):
        name = request["name"]
        assert row["prompt"] == len(request["ids"]) and name == row["name"]
        if row["kind"] == "suite":
            assert request["ids"][-2:] == [248068, 248069] and row["processed"] == request["limit"]
            assert row["prompt"] == historical["lengths"][name]
    print("arm decode wall mean_1_plus_accepted mean_emitted pooled_emitted accepted drafted rounds bonus_omitted draft_ms verify_ms")
    results = {}
    anchors = {}
    for name in ("tether3", "mtp3", "tether2", "mtp2"):
        cfg, *rows = load(root / f"{name}.jsonl")
        k, mtp = int(name[-1]), name.startswith("mtp")
        assert cfg["depth"] == k and cfg["drafter"] == ("mtp" if mtp else "tether-v4")
        assert all(cfg[key] == config[key] for key in
                   ("tf32_override", "exl3_trunk_bf16", "seams", "chunk", "tokens_in_vocab", "draft_width"))
        assert cfg["target_pool_bytes"]["used"] == 20291052168 + (723920896 if mtp else 0)
        assert cfg["loaded_pool_bytes"]["used"] == 20291052168 + (723920896 if mtp else 787128960)
        points = {}
        omitted = 0
        for row, ref in zip(rows, plain, strict=True):
            assert all(row[key] == ref[key] for key in ("tokens", "processed", "stop", "prompt", "kind", "name"))
            if ref["kind"] != "suite":
                continue
            path, extra = rounds(row, k, mtp)
            omitted += extra
            anchors[name, row["name"]] = path
            s = row["spec"]
            points[row["name"]] = dict(processed=row["processed"], emitted=row["processed"] - 1 - s["plain_steps"],
                decode=(row["processed"] - 1) / (row["wall_s"] - s["first_token_ms"] / 1000),
                wall=row["processed"] / row["wall_s"], draft=s["draft_ms"] - s["draft_prefill_ms"],
                verify=s["verify_ms"], rounds=s["rounds"], accepted=s["accepted"], drafted=s["drafted"])
        assert list(points) == list(domains)
        def total(key):
            return sum(x[key] for x in points.values())
        n = total("rounds")
        print(name, *(round(geometric_mean(x[key] for x in points.values()), 3) for key in ("decode", "wall")),
              round(mean(1 + x["accepted"] / x["rounds"] for x in points.values()), 5),
              round(mean(x["emitted"] / x["rounds"] for x in points.values()), 5),
              round(total("emitted") / n, 5), total("accepted"), total("drafted"), n, omitted,
              *(round(total(key) / n, 4) for key in ("draft", "verify")))
        results[name] = points
    for k in (3, 2):
        scores, common = defaultdict(list), Counter()
        for req, domain in domains.items():
            t, m = (results[f"{a}{k}"][req] for a in ("tether", "mtp"))
            scores[domain].append((t["emitted"] / t["rounds"], m["emitted"] / m["rounds"]))
            tp, mp = (anchors[f"{a}{k}", req] for a in ("tether", "mtp"))
            for p in tp.keys() & mp.keys():
                if p + k + 1 > t["processed"]:
                    continue
                common["anchors"] += 1
                common["wins"] += tp[p] > mp[p]
                common["losses"] += tp[p] < mp[p]
                for j in range(1, k + 1):
                    common[f"t{j}"] += tp[p] >= j
                    common[f"m{j}"] += mp[p] >= j
        print("K", k, "shared full-budget anchors", dict(common))
        print("domain requests mean_emitted_tether mean_emitted_mtp")
        for domain, values in scores.items():
            print(domain, len(values), *(round(mean(rate), 4) for rate in zip(*values)))
    return results


if __name__ == "__main__":
    measure(*map(Path, sys.argv[1:]))
