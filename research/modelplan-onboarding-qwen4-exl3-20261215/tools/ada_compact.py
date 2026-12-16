"""A/B the shared EXL3 head with Tether's committed-token vocabulary rule."""
import json
from pathlib import Path
from statistics import geometric_mean
import subprocess
import sys

from ada_admission import check_widths, read


def compact_count(case, row):
    def needs_full(ids):
        return any(98304 <= token < 248000 for token in ids)

    count, pos = 0, 1
    spec = row["spec"]
    for (proposed, _), (end, _) in zip(spec["block_widths"], spec["round_wall_ms"]):
        if proposed >= 2 and not needs_full(case["ids"]) and not needs_full(row["tokens"][:pos]):
            count += 1
        pos = end
    return count


def campaign(binary, model, tether, inputs, baseline, out, recheck=False):
    cases = read(inputs)
    plain_cfg, *plain = read(baseline / "speed-k0.jsonl")
    assert plain_cfg["drafter"] == "none" and len(plain) == len(cases) == 26
    control = {r["name"]: r for r in plain}
    assert len(control) == 26
    example = next(c for c in cases if c["name"] == "queue-0")
    assert control["queue-0"]["stop"] is None
    for k in (8, 2, 3):
        if k == 8:
            # Force the first prediction to each width with a short budget.
            plan = [dict(example, limit=w+2, compact=True, audit_head=True) for w in range(2, 9)]
        else:
            plan = [dict(c, compact=compact) for c in cases
                    for compact in ((True, False) if c["name"].endswith("-1") else (False, True))]
        src, raw, log = (out / f"k{k}.{ext}" for ext in ("input.jsonl", "jsonl", "log"))
        if not recheck:
            with src.open("x") as f:
                for c in plan:
                    print(json.dumps(c), file=f)
            with src.open() as f, raw.open("x") as g, log.open("x") as h:
                subprocess.run([binary.resolve(), model, str(k), "128", "--tether", tether],
                               stdin=f, stdout=g, stderr=h, check=True)
        assert read(src) == plan
        cfg, *rows = read(raw)
        assert cfg["mtp_loaded"] is False and cfg["drafter"] == "tether-v4" and cfg["depth"] == k
        assert cfg["chunk"] == 128 and cfg["tf32_override"] is None
        assert cfg["exl3_trunk_bf16"] and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0"
        assert cfg["loaded_pool_bytes"]["used"] - cfg["target_pool_bytes"]["used"] == 787128960
        if k != 8:
            old, *full = read(baseline / f"speed-k{k}.jsonl")
            assert old["depth"] == k and old["drafter"] == "tether-v4" and len(full) == 26
            fixed = {r["name"]: r["spec"] for r in full}
        groups = {False: [], True: []}
        for c, r in zip(plan, rows, strict=True):
            ref = control[c["name"]]
            assert r["name"] == c["name"] and r["kind"] == c["kind"] and r["prompt"] == len(c["ids"])
            assert r["compact"] is c["compact"] and r["audit_head"] is (k == 8)
            assert r["tokens"] == ref["tokens"][:c["limit"]], (k, c["name"], c["compact"])
            s = r["spec"]
            assert not s["adaptive"] and not s["cutoff"] and s["fixed_cost"] is None
            assert r["compact_rounds"] == (compact_count(c, r) if c["compact"] else 0)
            if k == 8:
                assert r["stop"] is None and r["processed"] == c["limit"]
                assert s["block_widths"][0] == [c["limit"]-2]*2 and r["compact_rounds"] > 0
                check_widths(s, k, c["limit"])
                continue
            assert (r["processed"], r["stop"]) == (ref["processed"], ref["stop"])
            if not c["compact"] or r["compact_rounds"] == 0:
                b = fixed[c["name"]]
                assert all(s[key] == b[key] for key in ("rounds", "drafted", "accepted"))
                assert [x for x, _ in s["round_wall_ms"]] == [x for x, _ in b["round_wall_ms"]]
            if c["kind"] == "speed":
                assert r["processed"] == len(r["tokens"]) == c["limit"] == 192
                check_widths(s, k, c["limit"])
                groups[c["compact"]].append(r)
        if k == 8:
            print("bitwise shared projection and masks passed at widths 2..8", flush=True)
            continue
        for compact, group in groups.items():
            assert len(group) == 16
            rounds = sum(r["spec"]["rounds"] for r in group)
            used = sum(r["compact_rounds"] for r in group)
            assert (0 < used < rounds) if compact else used == 0
            print(k, "compact" if compact else "full", "rounds", rounds, "compact", used,
                  "accepted", sum(r["spec"]["accepted"] for r in group),
                  "draft_ms", round(sum(r["spec"]["draft_ms"] for r in group)/rounds, 4),
                  "decode", round(geometric_mean(191/(r["wall_s"] - r["spec"]["first_token_ms"]/1000)
                                                 for r in group), 3),
                  "wall", round(geometric_mean(192/r["wall_s"] for r in group), 3), flush=True)


if __name__ == "__main__":
    campaign(*map(Path, sys.argv[1:7]), recheck="--recheck" in sys.argv)
