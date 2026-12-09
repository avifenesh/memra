#!/usr/bin/env python3
"""Lossy cache-aware routing on Mia: teacher-forced top-1 agreement with exact greedy, free-running divergence + text, speed."""
import json, os, statistics, subprocess, sys, time
sys.argv = [sys.argv[0]] + ["--sizes", "8192", "--kinds", "prose"] + sys.argv[1:]
exec(open("/data/workspace/bench/lc_bench.py").read().split("t0 = time.time()")[0])
srv = subprocess.Popen([B, "--model", M, "266240", "8184", str(a.mib), "--session-contexts", os.environ.get("CTXS", "266240,266240,16384,16384")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=open("/tmp/lab_server.err", "w"), text=True, env=env)
print("ready", json.loads(srv.stdout.readline()).get("event"), flush=True)
base = {"expert_schedule": "decayed_visit_retained_wave", "expert_wave_transfer": "overlap_gather_grouped_resident_first",
        "grouped_expert_products": True, "mapped_gate_up": True, "joint_q8_attention": True}
N = int(os.environ.get("NTOK", "192")); BON = [float(b) for b in os.environ.get("BONUS", "0,0.05,0.1,0.2,0.4").split(",")]
res = {}
for kind in os.environ.get("KINDS2", "prose,code").split(","):
    ids = fit(kind, 8184); truth = None; res[kind] = {}
    tin = os.environ.get("TRUTH_IN")
    if tin and os.path.exists(tin):
        truth = json.load(open(tin))[kind]
    def prefill():
        rpc(srv, {"reset_session": True}); return rpc(srv, {"prefill_sessions": [[0, 0, ids, True]], **popts})["tokens"][0]
    for b in BON:
        cur = prefill(); got = [cur]; dts = []
        for i in range(N):
            r = rpc(srv, {"decode_sessions": [[0, cur]], "residency_bonus": b, **base})
            if r.get("event") != "decoded_sessions": print("ERR", str(r)[:300], flush=True); break
            cur = r["tokens"][0]; got.append(cur)
            if i >= 8: dts.append(r["elapsed_s"])
        if truth is None:
            truth = got
            tout = os.environ.get("TRUTH_OUT")
            if tout:
                old = json.load(open(tout)) if os.path.exists(tout) else {}
                old[kind] = truth; json.dump(old, open(tout, "w"))
        div = next((i for i in range(min(len(got), len(truth))) if got[i] != truth[i]), None)
        # teacher forced: feed the exact stream, compare the biased argmax with the exact next token
        prefill(); hit = tot = 0; pos = 0
        while pos < N:
            chunk = truth[pos: pos + 8]
            if len(chunk) < 2: break
            r = rpc(srv, {"decode_sessions": [[0, chunk[0]]], "span_rows": [[0, chunk]], "residency_bonus": b, **base})
            if r.get("event") != "decoded_sessions": print("TFERR", str(r)[:300], flush=True); break
            pred = r["tokens"]; want = truth[pos + 1: pos + 1 + len(pred)]
            hit += sum(p == w for p, w in zip(pred, want)); tot += len(want); pos += len(chunk)
        row = {"tok_s": round(len(dts) / sum(dts), 2), "first_divergence": div, "free_match": round(sum(x == y for x, y in zip(got, truth)) / len(truth), 3),
               "tf_top1": round(hit / max(1, tot), 4), "tf_n": tot}
        row["decode_ms"] = round(statistics.median(dts) * 1e3, 2)
        res[kind][str(b)] = row; print(kind, b, json.dumps(row), flush=True)
        m = detok(got); txt = m.get("reasoning_content", "") if isinstance(m, dict) else str(m)
        print("   text:", repr(txt)[:700], flush=True)
rpc(srv, {"reset_session": True})
json.dump(res, open(os.environ.get("OUT", "/data/workspace/bench/bias_lab.json"), "w"))
srv.stdin.close(); srv.wait(); print("LAB_DONE", flush=True)
