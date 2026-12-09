#!/usr/bin/env python3
"""Long-context Inkling benchmark on real content: TTFT, decode tok/s, coherence text.
usage: lc_bench.py --sizes 8192,32768 --kinds prose,code,agent --sessions 1|2 --decode 96"""
import argparse, glob, json, os, random, statistics, subprocess, sys, time
B = os.environ.get("BIN", "/data/workspace/serving/inkling2-dev.native"); M = os.environ.get("MODEL", "/data/models/mel-3.17bpw")
ap = argparse.ArgumentParser()
ap.add_argument("--sizes", default="8192"); ap.add_argument("--kinds", default="prose")
ap.add_argument("--sessions", default="1"); ap.add_argument("--decode", type=int, default=96)
ap.add_argument("--ctx", type=int, default=266240); ap.add_argument("--chunk", type=int, default=8192)
ap.add_argument("--mib", type=int, default=70000); ap.add_argument("--nsess", type=int, default=2)
ap.add_argument("--opts", default="wave"); ap.add_argument("--mix", default=""); ap.add_argument("--out", default="/tmp/lc_results.jsonl")
a = ap.parse_args()

def rpc(p, obj):
    p.stdin.write(json.dumps(obj) + "\n"); p.stdin.flush()
    line = p.stdout.readline()
    if not line: raise RuntimeError("server exited")
    r = json.loads(line)
    if r.get("event") == "error": raise RuntimeError(json.dumps(r)[:2000])
    return r

codec = subprocess.Popen([B, "--chat-codec", M], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def tok(messages): return rpc(codec, {"messages": messages})["tokens"]
def detok(ids): return rpc(codec, {"decode_tokens": ids})["message"]

NEEDLE = "Note for the reader: the archive passphrase is violet-harbor-1812."
def prose_text():
    t = open("/data/workspace/bench/corpus/warpeace.txt").read()
    return t[t.find("CHAPTER I"):] + "\n\n" + open("/data/workspace/bench/corpus/moby.txt").read()
def prose2_text():
    return open("/data/workspace/bench/corpus/moby.txt").read() + "\n\n" + open("/data/workspace/bench/corpus/fr_miserables.txt").read() + "\n\n" + open("/data/workspace/bench/corpus/warpeace.txt").read()[1500000:]
def code_text():
    fs = sorted(glob.glob("/data/workspace/source/crates/memra-engine/src/inkling2_gpu/*.rs")) + \
         sorted(glob.glob("/data/workspace/source/crates/memra-engine/src/*.rs"))
    return "".join(f"\n// ===== FILE: {f.split('/source/')[1]} =====\n" + open(f).read() for f in fs)
def build(kind, body):
    if kind in ("prose", "prose2"):
        at = int(len(body) * (0.37 if kind == "prose" else 0.71)); at = body.find("\n\n", at)
        body = body[:at] + "\n\n" + NEEDLE + "\n\n" + body[at:]
        return [{"role": "user", "content": "Read this text carefully.\n\n" + body +
            "\n\nQuestions: (1) What is the archive passphrase mentioned in the text? (2) In three sentences, what happens in the last chapter of the excerpt above?"}]
    if kind == "code":
        return [{"role": "user", "content": "Here is part of a Rust/CUDA inference engine.\n" + body +
            "\n\nExplain in a short paragraph what the function `plan` in staged_prefill.rs does, and name one risk in it."}]
    # agent: tool-using coding agent transcript built from real files
    sysmsg = ("You are a coding agent working in the memra repository. Tools: read_file(path), grep(pattern), "
              "run(cmd). Think briefly, then answer with a concrete patch plan.")
    msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "Prefill of long prompts is slow. Find where host RAM cache insertion is gated and propose a fix."}]
    parts = body.split("\n// ===== FILE: ")
    for p in parts[1:]:
        name, _, src = p.partition(" =====\n")
        msgs.append({"role": "assistant", "content": f"I will read {name}.\n<tool_call>read_file({name})</tool_call>"})
        msgs.append({"role": "user", "content": f"<tool_result>\n{src}\n</tool_result>"})
    msgs.append({"role": "user", "content": "That is everything relevant. Give your diagnosis and the patch plan now."})
    return msgs

def fit(kind, target):
    src = prose_text() if kind == "prose" else prose2_text() if kind == "prose2" else code_text()
    while len(src) < target * 6: src = src + src
    lo, hi = 1000, len(src)
    best = None
    for _ in range(14):
        mid = (lo + hi) // 2
        body = src[:mid]
        if kind == "agent":
            body = "\n// ===== FILE: x =====\n".join([""] ) + body
        ids = tok(build(kind, body))
        if len(ids) <= target: best = ids; lo = mid
        else: hi = mid
        if best and target - len(best) < 64: break
    return best

env = os.environ.copy()
env.update({"MEMRA_INKLING_FULL_KV":"q8","MEMRA_INKLING_WINDOW_KV":"q8","MEMRA_INKLING_EXL3_HOST_RANKS":"0",
 "MEMRA_INKLING_EXL3_HOST_SINGLE_DECODE_RANKS":"0","MEMRA_INKLING_ON_DEMAND_FULL_KV":"1",
 "MEMRA_INKLING_EXL3_SHARE_EXPERT_MIX_TAIL":"1","MEMRA_INKLING_EXL3_EXPERT_PAIR_TILE":"1024",
 "MEMRA_INKLING_EXL3_REUSE_STAGED_PREFILL":"1","MEMRA_INKLING_COMPACT_WINDOW_KV":"1","MEMRA_INKLING_PACKED_WINDOW_TILE":"128",
 "MEMRA_INKLING_PACKED_SCORE_ROWS":"1","MEMRA_INKLING_EXL3_DECODE_TRANSITION_HINTS":"/data/workspace/bench/decode-transition-hints.json",
 "MEMRA_INKLING_LAYER_GRAPHS":"1","MEMRA_INKLING_EXL3_CONTIGUOUS_UPLOADS":"1"})
env.setdefault("MEMRA_INKLING_EXL3_LAYER_CACHE_FILE", "/data/workspace/bench/policy_70g.json")
env.setdefault("MEMRA_INKLING_PIN_HOST_GIB", "56"); env.setdefault("MEMRA_INKLING_HOST_RAM_CACHE_GIB", "0")
opts = {} if a.opts == "none" else {"expert_schedule":"decayed_visit_retained_wave","expert_wave_transfer":"overlap_gather_grouped_resident_first",
        "grouped_expert_products":True,"mapped_gate_up":True,"joint_q8_attention":True}

popts = json.loads(os.environ.get("PREFILL_OPTS", json.dumps({"expert_major_prefill": True, "reuse_staged_prefill": True,
    "expert_wave_transfer": "overlap_gather_grouped_resident_first", "grouped_expert_products": True, "mapped_gate_up": True})))
cases = []
for size in [int(s) for s in a.sizes.split(",")]:
    for kind in a.kinds.split(","):
        cases.append((size, kind, fit(kind, size)))
        print(f"prepared {kind}@{size}: {len(cases[-1][2])} tokens", flush=True)

t0 = time.time()
srv = subprocess.Popen([B, "--model", M, str(a.ctx), str(a.chunk), str(a.mib), str(a.nsess)], stdin=subprocess.PIPE,
                       stdout=subprocess.PIPE, stderr=open("/tmp/lc_server.err", "a"), text=True, env=env)
import threading
def watchdog():
    low = 0
    while srv.poll() is None:
        try:
            anon = int([l for l in open("/proc/meminfo") if l.startswith("AnonPages")][0].split()[1]) / 1048576
        except Exception:
            anon = 0
        low = low + 1 if anon > float(os.environ.get("MAX_ANON_GIB", "112")) else 0
        if low >= 2:
            print(f"WATCHDOG: AnonPages {anon:.1f} GiB, killing server", flush=True); srv.kill(); os._exit(3)
        time.sleep(1)
threading.Thread(target=watchdog, daemon=True).start()
ready = json.loads(srv.stdout.readline())
print(f"server ready in {time.time()-t0:.0f}s memory={ready.get('memory')}", flush=True)

def prefill(sid, ids):
    t = time.time(); last = None; tiles = []
    for off in range(0, len(ids), a.chunk):
        part = ids[off:off + a.chunk]; end = off + len(part) >= len(ids)
        t1 = time.time()
        r = rpc(srv, {"prefill_sessions": [[sid, off, part, end]], **popts})
        tiles.append(round(time.time() - t1, 2))
        c = r.get("counters", {})
        print(f"   tile {off}: {tiles[-1]}s counters={json.dumps({k: v for k, v in c.items() if isinstance(v, (int, float)) and v})[:600]}", flush=True)
        if end: last = r["tokens"][0]
    return last, time.time() - t, tiles

out = open(a.out, "a")
for (size, kind, ids), nsess in [(c, n) for c in cases for n in [int(x) for x in a.sessions.split(",")]]:
    rpc(srv, {"reset_session": True})
    sess = list(range(nsess))
    firsts, ttfts, tiles_all = [], [], []
    mix = a.mix.split(",") if a.mix else []
    per = {s: (fit(mix[s], size) if s < len(mix) and mix[s] != kind else ids) for s in sess}
    for s in sess:
        f, dt, tiles = prefill(s, per[s]); firsts.append(f); ttfts.append(dt); tiles_all.append(tiles)
        print(f"{kind}@{len(ids)} s{s}: TTFT {dt:.1f}s ({len(ids)/dt:.0f} tok/s) tiles={tiles}", flush=True)
    gen = [[f] for f in firsts]; cur = firsts[:]
    for bonus in [float(b) for b in os.environ.get("BONUSES", "0.1,0").split(",")]:
        opts["residency_bonus"] = bonus
        steps = []; ctrs = []
        for i in range(a.decode):
            r = rpc(srv, {"decode_sessions": [[s, cur[j]] for j, s in enumerate(sess)], **opts})
            cur = r["tokens"]; steps.append(r["elapsed_s"]); ctrs.append(r.get("counters", {}))
            for j in range(len(sess)): gen[j].append(cur[j])
        meas = steps[8:] if len(steps) > 16 else steps
        mean = statistics.mean(meas); med = statistics.median(meas)
        rec = {"bonus": bonus, "kind": kind, "prompt_tokens": len(ids), "sessions": len(sess), "ttft_s": [round(x, 2) for x in ttfts],
               "prefill_tok_s": [round(len(ids) / x, 1) for x in ttfts], "decode_ms_mean": round(mean * 1e3, 2),
               "decode_ms_med": round(med * 1e3, 2), "tok_s_per_session": round(1 / mean, 2), "agg_tok_s": round(len(sess) / mean, 2),
               "p90_ms": round(sorted(meas)[int(len(meas) * .9)] * 1e3, 2),
               "decode_counters_mean": {k: round(statistics.mean(c.get(k, 0) for c in ctrs[8:] or ctrs), 2) for k in sorted(set().union(*[set(c) for c in ctrs])) if all(isinstance(c.get(k, 0), (int, float)) for c in ctrs)},
               "text": [detok(g) for g in gen]}
        print(json.dumps({k: v for k, v in rec.items() if k != "text"}), flush=True)
        for j, t in enumerate(rec["text"]): print(f"--- text s{j}:", json.dumps(t)[:1500], flush=True)
        out.write(json.dumps(rec) + "\n"); out.flush()
srv.stdin.close(); srv.wait(); print("LC_DONE", flush=True)
