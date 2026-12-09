#!/usr/bin/env python3
import json, os, subprocess, time, glob
B = "/data/workspace/serving/inkling2-dev.native"; M = "/data/models/mia-2.35bpw"; C = "/data/workspace/bench/corpus/"
def cut(p, n, s=0): return open(p, errors="ignore").read()[s:s + n]
code = "".join(open(f).read() for f in sorted(glob.glob("/data/workspace/source/crates/memra-engine/src/inkling2_gpu/*.rs"))[6:12])
tasks = [
  ("en", [{"role": "user", "content": cut(C + "warpeace.txt", 12000, 900000) + "\n\nContinue the story for a few paragraphs in the same style."}]),
  ("code", [{"role": "user", "content": code[:12000] + "\n\nRewrite the first function above with clearer names and explain each change."}]),
  ("ru", [{"role": "user", "content": cut(C + "ru_wiki.txt", 9000, 20000) + "\n\nПродолжи текст по-русски в том же стиле, три абзаца."}]),
]
srv = subprocess.Popen([B, "--model", M, "266240", "8184", "70000", "2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("/tmp/trace_server.err", "w"), text=True, env=os.environ.copy())
print(json.loads(srv.stdout.readline()).get("event"), flush=True)
for name, msgs in tasks:
    t = time.time()
    srv.stdin.write(json.dumps({"messages": msgs, "max_tokens": 200, "routing_trace": True, "expert_major_prefill": True, "reuse_staged_prefill": True,
        "expert_wave_transfer": "overlap_gather_grouped_resident_first", "grouped_expert_products": True, "mapped_gate_up": True, "prefill_chunk": 8184}) + "\n"); srv.stdin.flush()
    while True:
        r = json.loads(srv.stdout.readline())
        if r.get("event") in ("done", "error"): break
    if r.get("event") == "error": print(name, r, flush=True); continue
    json.dump({"prompt_ids": r["prompt_ids"], "tokens": r["tokens"], "trace": r["routing_trace"]}, open(f"/data/workspace/bench/trace_{name}.json", "w"))
    print(name, len(r["prompt_ids"]), len(r["tokens"]), len(r["routing_trace"]), f"{time.time()-t:.0f}s", flush=True)
srv.stdin.close(); srv.wait(); print("TRACE_DONE", flush=True)
