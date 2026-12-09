#!/usr/bin/env python3
"""Real multi-language tasks through the generate path with routing histograms: coherence text + expert counts."""
import json, os, subprocess, sys, time, glob
B = os.environ.get("BIN", "/data/workspace/serving/inkling2-dev.native"); M = os.environ.get("MODEL", "/data/models/mia-2.35bpw")
C = "/data/workspace/bench/corpus/"
def cut(path, chars, start=0): return open(path, errors="ignore").read()[start:start + chars]
code = "".join(open(f).read() for f in sorted(glob.glob("/data/workspace/source/crates/memra-engine/src/inkling2_gpu/*.rs"))[:6])
tasks = [
  ("en_prose", [{"role": "user", "content": "Here is a passage.\n\n" + cut(C + "warpeace.txt", 14000, 200000) + "\n\nSummarize what happens in this passage in five sentences and name the main characters."}]),
  ("fr", [{"role": "user", "content": "Voici un extrait.\n\n" + cut(C + "fr_miserables.txt", 12000, 60000) + "\n\nRésume cet extrait en français en cinq phrases et explique le caractère du personnage principal."}]),
  ("ru", [{"role": "user", "content": "Вот статья.\n\n" + cut(C + "ru_wiki.txt", 12000) + "\n\nКратко перескажи статью по-русски в пяти предложениях и назови главных героев романа."}]),
  ("he", [{"role": "user", "content": "הנה מאמר.\n\n" + cut(C + "he_wiki.txt", 10000) + "\n\nסכם את המאמר בעברית בחמישה משפטים ומנה שלוש עובדות חשובות על העיר."}]),
  ("code", [{"role": "user", "content": "Rust source of an inference engine:\n" + code[:14000] + "\n\nExplain what these modules do and point out one possible bug, with the function name."}]),
  ("agent", [{"role": "system", "content": "You are a coding agent. Tools: read_file(path), grep(pattern), run(cmd). Answer with a short plan and the first tool call."},
             {"role": "user", "content": "Our prefill is slow on long prompts. Here is the file you asked for:\n<tool_result>\n" + code[14000:26000] + "\n</tool_result>\nWhat do you do next?"}]),
]
env = os.environ.copy()
srv = subprocess.Popen([B, "--model", M, "266240", "8192", "70000", "2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("/tmp/hist_server.err", "w"), text=True, env=env)
print("ready", json.loads(srv.stdout.readline()).get("event"), flush=True)
counts = [[0.0] * 384 for _ in range(48)]
out = {}
for name, msgs in tasks:
    t = time.time()
    srv.stdin.write(json.dumps({"messages": msgs, "max_tokens": 192, "routing_histogram": True, "expert_major_prefill": True, "reuse_staged_prefill": True, "expert_wave_transfer": "overlap_gather_grouped_resident_first", "grouped_expert_products": True, "mapped_gate_up": True, "prefill_chunk": 8192}) + "\n"); srv.stdin.flush()
    r = None
    while True:
        line = srv.stdout.readline()
        if not line: raise SystemExit("server exited")
        r = json.loads(line)
        if r.get("event") in ("done", "error"): break
    if r.get("event") == "error": print(name, "ERROR", r, flush=True); continue
    for layer, ex in r["routing_histogram"].items():
        for e, (c, _) in ex.items(): counts[int(layer)][int(e)] += c
    msg = r.get("message") or r.get("response") or {}
    out[name] = {"prompt_tokens": r.get("prompt_tokens"), "ttft_s": r.get("ttft_s"), "decode_tok_s": r.get("decode_tok_s"), "message": msg}
    print(name, json.dumps(out[name], ensure_ascii=False)[:1500], f"({time.time()-t:.0f}s)", flush=True)
json.dump({"counts": counts}, open("/data/workspace/bench/hist_counts.json", "w"))
json.dump(out, open("/data/workspace/bench/hist_texts.json", "w"), ensure_ascii=False, indent=1)
srv.stdin.close(); srv.wait(); print("HIST_DONE", flush=True)
