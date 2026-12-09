#!/usr/bin/env python3
"""8K decode lab: one server, several per-request decode schedules; C1, C2, C4 on real prompts."""
import json, os, statistics, subprocess, sys, time
sys.argv = [sys.argv[0]] + ["--sizes", "8192", "--kinds", "prose"]
exec(open("/data/workspace/bench/lc_bench.py").read().split("t0 = time.time()")[0])  # reuse fit/tok/build/env
prompts = {k: fit(k, 8184) for k in ("prose", "prose2", "code", "agent")}
print({k: len(v) for k, v in prompts.items()}, flush=True)
srv = subprocess.Popen([B, "--model", M, "266240", "8184", str(a.mib), "--session-contexts", os.environ.get("CTXS", "266240,266240,16384,16384")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=open("/tmp/lab_server.err", "w"), text=True, env=env)
_r = srv.stdout.readline(); print("READY", _r.strip()[:6000], flush=True)
base = {"expert_schedule": "transition_retained_wave", "expert_wave_transfer": "overlap_gather_grouped_resident_first",
        "grouped_expert_products": True, "mapped_gate_up": True, "joint_q8_attention": True}
variants = json.loads(os.environ.get("VARIANTS", "null")) or {
    "base": base,
    "decayed": {**base, "expert_schedule": "decayed_visit_retained_wave"},
    "visit": {**base, "expert_schedule": "visit_retained_wave"},
    "retained": {**base, "expert_schedule": "retained_wave"},
    "plain": {},
}
order = os.environ.get("MIXES", "prose|prose,prose2|prose,prose2,code,agent").split("|")
def run(mix, opts, steps=48):
    rpc(srv, {"reset_session": True})
    cur = []
    for s, k in enumerate(mix.split(",")):
        ids = prompts[k]; last = None
        for off in range(0, len(ids), 8184):
            part = ids[off:off + 8184]; end = off + len(part) >= len(ids)
            r = rpc(srv, {"prefill_sessions": [[s, off, part, end]], **popts})
            if end: last = r["tokens"][0]
        cur.append(last)
    ts, ms, pf, hf, hw = [], [], [], [], []; early = []; fills = []
    for i in range(steps):
        r = rpc(srv, {"decode_sessions": [[j, t] for j, t in enumerate(cur)], **opts})
        cur = r["tokens"]
        if i < 8: early.append(r["elapsed_s"])
        if i in (0, steps - 1): fills.append(r.get("slot_fill"))
        if i >= 8: ts.append(r["elapsed_s"]); ms.append(r["counters"].get("expert_cache_misses", 0)); pf.append(r["counters"].get("prefetched_experts", 0)); hf.append(r["counters"].get("host_forward_ns", 0) / 1e6); hw.append(r["counters"].get("host_ids_wait_ns", 0) / 1e6)
    m = statistics.median(ts)
    return {"sessions": len(cur), "med_ms": round(m * 1e3, 2), "agg_tok_s": round(len(cur) / m, 2), "per_session": round(1 / m, 2), "misses": round(statistics.mean(ms), 1), "prefetched": round(statistics.mean(pf), 1), "host_forward_ms": round(statistics.mean(hf), 2), "ids_wait_ms": round(statistics.mean(hw), 2), "first8_ms": round(statistics.mean(early) * 1e3, 1), "slot_fill": fills}
res = {}
for name, opts in variants.items():
    for mix in order:
        try:
            out = run(mix, opts)
        except Exception as e:
            out = {"error": str(e)[:300]}
            rpc(srv, {"reset_session": True})
        res[f"{name}|{mix}"] = out
        print(name, mix, json.dumps(out), flush=True)
json.dump(res, open(os.environ.get("OUT", "/data/workspace/bench/lab.json"), "w"))
srv.stdin.close(); srv.wait(); print("LAB_DONE", flush=True)
