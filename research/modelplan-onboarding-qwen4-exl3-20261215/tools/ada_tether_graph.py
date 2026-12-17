"""Compare request-scoped Tether graph capture against eager at fixed depth."""
import json
from pathlib import Path
from statistics import geometric_mean
import subprocess
import sys

from ada_admission import check_widths, read


def check_pair(c, eager, graph, k):
    for row in (eager, graph):
        assert row["name"] == c["name"] and row["prompt"] == len(c["ids"])
        assert row["kind"] == c["kind"]
        s = row["spec"]
        assert s["draft_graph"] is (row is graph)
        assert s["audit_graph"] is (row is graph and c["kind"] == "audit")
        captures = sum(n == k for n, _ in s["block_widths"][1:])
        assert s["draft_graph_rounds"] == (captures if row is graph else 0)
        assert all(a == b for a, b in s["block_widths"])
        if c["kind"] == "speed":
            assert len(row["tokens"]) == row["processed"] == 192 and row["stop"] is None
            assert captures > 0
            check_widths(s, k, c["limit"])
    for key in ("tokens", "processed", "stop"):
        assert eager[key] == graph[key], (c["name"], key)
    a, b = eager["spec"], graph["spec"]
    for key in ("rounds", "drafted", "accepted", "block_widths", "accept_hist", "plain_steps"):
        assert a[key] == b[key], (c["name"], key)
    assert [x for x,_ in a["round_wall_ms"]] == [x for x,_ in b["round_wall_ms"]]


def run(binary, model, tether, inputs, edges, baseline, out, recheck=False):
    cases = read(inputs)
    _, *plain = read(baseline / "speed-k0.jsonl")
    assert len(cases) == len(plain) == 26
    control = {r["name"]: r for r in plain}
    # Force changes to the live window count, the residual ring and the
    # 16+1008 boundary, including a prefill that starts beyond that boundary.
    audit = [dict(c, kind="audit") for c in read(edges)
             if c["name"] in ("edge-2", "edge-127", "edge-255", "edge-257", "edge-3049")]
    q = next(c for c in cases if c["name"] == "queue-0")
    audit += [dict(q, kind="audit", name="wrap", limit=320),
              dict(q, kind="audit", name="slide", ids=[198]* (1019-len(q["ids"])) + q["ids"], limit=60)]
    for k in (3, 2):
        plan = []
        for c in audit + cases:
            for graph in ((True,False) if c["name"].endswith("-1") else (False,True)):
                plan.append(dict(c, draft_graph=graph, audit_graph=graph and c["kind"] == "audit"))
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
        assert len(plan) == len(rows) and cfg["depth"] == k and cfg["chunk"] == 128
        assert cfg["drafter"] == "tether-v4" and cfg["mtp_loaded"] is False
        assert cfg["exl3_trunk_bf16"] and cfg["tf32_override"] is None
        assert cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0"
        assert cfg["loaded_pool_bytes"]["used"]-cfg["target_pool_bytes"]["used"] == 787128960
        for i in range(0,len(plan),2):
            c = plan[i]
            pair = rows[i:i+2]
            if c["draft_graph"]:
                pair.reverse()
            check_pair(c, *pair, k)
            if c["kind"] == "audit":
                if c["name"] in ("wrap", "slide"):
                    assert pair[1]["processed"] + pair[1]["prompt"] > (1028 if c["name"]=="slide" else 260)
                    assert pair[1]["spec"]["draft_graph_rounds"] > 0
            else:
                for key in ("tokens","processed","stop"):
                    assert control[c["name"]][key] == pair[0][key], (c["name"],key)
        print(k,"bitwise audited replays",sum(r["spec"]["draft_graph_rounds"] for r in rows
                                             if r["kind"] == "audit"),flush=True)
        for flag in (False,True):
            group = [r for r in rows if r["kind"] == "speed" and r["spec"]["draft_graph"] == flag]
            assert len(group) == 16
            def total(key):
                return sum(r["spec"][key] for r in group)
            print(k, "graph" if flag else "eager", "rounds", total("rounds"),
                  "replayed", total("draft_graph_rounds"), "accepted", total("accepted"),
                  "draft_ms", round(total("draft_ms")/total("rounds"),4),
                  "decode", round(geometric_mean(191/(r["wall_s"]-r["spec"]["first_token_ms"]/1000)
                                                 for r in group),3),
                  "wall", round(geometric_mean(192/r["wall_s"] for r in group),3),flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:8]), recheck="--recheck" in sys.argv)
