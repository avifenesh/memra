"""Check a single integrated 4090 run against the original eight-slot receipts."""
import json
from pathlib import Path
from statistics import geometric_mean
import sys


def load(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def http(p):
    plain = load(p / "k0.jsonl")
    assert len(plain) == 30 and all(r["spec"] is None for r in plain)
    for k in (2, 8):
        rows = load(p / f"k{k}.jsonl")
        for x, y in zip(plain, rows, strict=True):
            assert dict(y, spec=None) == x
            s = y["spec"]
            if s:
                assert 0 <= s["accepted"] <= s["drafted"] <= k*s["rounds"]
                assert s["acceptance_rate"] == s["accepted"]/s["drafted"]
        assert sum(bool(r["spec"]) for r in rows) == 27
        assert sum(r["cached"] > 0 for r in rows) == 5


def check(root, old):
    assert (root/"status.tsv").read_text().splitlines() == [
        f"{s}\tok" for s in ("gpu", "causal", "tether", "rollback", "replay",
                             "http-published", "sweep-published", "http-candidate", "sweep-candidate")]
    for w, r in zip(range(2, 10), load(root/"rollback.log"), strict=True):
        assert r["width"] == w and r["ring"] == 256 and r["capacity"] == 1100
        assert r["after"] - r["before"] == r["rollback_bytes"] == 11632640 + w*63930372 - 62914560
    print("target\tarm\tdepth\tdecode\twall\taccepted\tdrafted\trounds\tdraft_ms\tverify_ms\ttarget_bytes\tloaded_bytes\temitted_per_round")
    for tag in ("published", "candidate"):
        http(root/f"http-{tag}")
        base = load(root/tag/"speed/speed-k0.jsonl")[0]["target_pool_bytes"]["used"]
        for sub, stem, depths, n in [("speed", "speed", [0,2,3,4,5,7,8], 26),
                                    ("mtp", "speed", [2], 26),
                                    ("boundary", "test", [0,1,3,8], 18),
                                    ("long", "short-retrieval", [0,3], 4)]:
            _, *plain = load(root/tag/("speed" if sub == "mtp" else sub)/f"{stem}-k0.jsonl")
            assert len(plain) == n
            for k in depths:
                name = Path(tag)/sub/f"{stem}-k{k}.jsonl"
                cfg, *rows = load(root/name)
                prior, *refs = load(old/name)
                for key in ("chunk","depth","drafter","tokens_in_vocab","draft_width","exl3_trunk_bf16","seams"):
                    assert cfg[key] == prior[key], (name, key)
                meta = json.loads((root/name).with_suffix(".meta.json").read_text())
                om = json.loads((old/name).with_suffix(".meta.json").read_text())
                assert meta["binary"] == "a6a7f8f697e7adfd3d99dfcaedb9d9420a6ca777d0b6d633db1b43c6fd4c02e0"
                assert meta["manifest"] == om["manifest"] and meta["inputs"] == om["inputs"]
                assert cfg["tf32_override"] is None and meta["settings"] == dict(om["settings"], NVIDIA_TF32_OVERRIDE=None)
                before, after = (cfg[key]["used"] for key in ("target_pool_bytes","loaded_pool_bytes"))
                if sub == "mtp":
                    assert after == before > base
                else:
                    assert before == base and after - before == (787128960 if k else 0)
                for row, ref, p in zip(rows, refs, plain, strict=True):
                    for key in ("name","kind","tokens","stop","prompt","processed"):
                        assert row[key] == ref[key] == p[key], (name, row["name"], key)
                    if not k:
                        continue
                    s, b = row["spec"], ref["spec"]
                    assert all(s[key] == b[key] for key in ("rounds","accepted","drafted"))
                    assert [i for i,_ in s["round_wall_ms"]] == [i for i,_ in b["round_wall_ms"]]
                    assert s["accepted"] <= s["drafted"] <= k*s["rounds"]
                    assert sum(s["accept_hist"]) == s["rounds"]
                    assert sum(i*x for i,x in enumerate(s["accept_hist"])) == s["accepted"]
                if n != 26:
                    continue
                timed = [r for r in rows if r["kind"] == "speed"]
                assert len(timed) == 16 and all(len(r["tokens"]) == r["processed"] == 192 for r in timed)
                assert all(a["tokens"] == b["tokens"] for a,b in zip(timed[:8],reversed(timed[8:]),strict=True))
                def first(r):
                    return r["spec"]["first_token_ms"]/1000 if k else r["token_times_s"][0]
                def total(key):
                    return sum(r["spec"][key] for r in timed) if k else 0
                rounds = total("rounds")
                emitted = sum(r["processed"]-1 for r in timed) - total("plain_steps")
                if k:
                    for r in timed:
                        s = r["spec"]
                        ends = [1] + [i for i, _ in s["round_wall_ms"]]
                        assert ends[-1] == r["processed"] and len(ends) == 1+s["rounds"]+s["plain_steps"]
                        # The last MTP round may end on a proposal without a bonus.
                        matches = [b-a-1 for a,b in zip(ends,ends[1:])][:s["rounds"]]
                        extra = s["accepted"] - sum(matches)
                        assert extra in (0,1) and (not extra or sub == "mtp")
                        matches[-1] += extra
                        assert len(matches) == sum(s["accept_hist"])
                        assert [matches.count(i) for i in range(k+1)] == s["accept_hist"]
                print(tag, cfg["drafter"], k,
                      round(geometric_mean(191/(r["wall_s"]-first(r)) for r in timed),3),
                      round(geometric_mean(192/r["wall_s"] for r in timed),3),
                      total("accepted"), total("drafted"), rounds,
                      round((total("draft_ms")-total("draft_prefill_ms"))/(rounds or 1),4),
                      round(total("verify_ms")/(rounds or 1),4), before, after,
                      round(emitted/rounds,5) if rounds else "-", sep="\t")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
