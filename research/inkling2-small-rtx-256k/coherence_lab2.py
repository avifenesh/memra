#!/usr/bin/env python3
"""Long real-prompt coherence check: five tasks (en, fr, ru, he, code), up to N tokens each, per residency bonus.
The code task is executed against tests. Output JSON with full texts for reading."""
import json, os, re, statistics, subprocess, sys, time
sys.argv = [sys.argv[0]] + ["--sizes", "8192", "--kinds", "prose"] + sys.argv[1:]
exec(open("/data/workspace/bench/lc_bench.py").read().split("t0 = time.time()")[0])
srv = subprocess.Popen([B, "--model", M, "266240", "8184", str(a.mib), "--session-contexts", os.environ.get("CTXS", "266240,266240,16384,16384")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=open("/tmp/lab_server.err", "w"), text=True, env=env)
print("ready", json.loads(srv.stdout.readline()).get("event"), flush=True)
base = {"expert_schedule": "decayed_visit_retained_wave", "expert_wave_transfer": "overlap_gather_grouped_resident_first",
        "grouped_expert_products": True, "mapped_gate_up": True, "joint_q8_attention": True}
N = int(os.environ.get("NTOK", "900")); BON = [float(b) for b in os.environ.get("BONUS", "0,0.1").split(",")]
EOS = 200006
PROMPTS = {
 "en": "Explain the practical trade-offs between Raft and Paxos for a team building a replicated key-value store. Give a recommendation in the end, in under 250 words.",
 "fr": "R\u00e9dige un e-mail professionnel court \u00e0 un client qui a re\u00e7u sa commande avec trois jours de retard : excuse-toi, explique la cause (gr\u00e8ve des transporteurs), propose un avoir de 10 % et termine par une formule de politesse.",
 "ru": "\u041e\u0431\u044a\u044f\u0441\u043d\u0438 \u043f\u0440\u043e\u0441\u0442\u044b\u043c\u0438 \u0441\u043b\u043e\u0432\u0430\u043c\u0438 \u0440\u0430\u0437\u043d\u0438\u0446\u0443 \u043c\u0435\u0436\u0434\u0443 TCP \u0438 UDP \u0438 \u043f\u0440\u0438\u0432\u0435\u0434\u0438 \u043f\u043e \u043e\u0434\u043d\u043e\u043c\u0443 \u043f\u0440\u0438\u043c\u0435\u0440\u0443 \u0434\u043b\u044f \u043a\u0430\u0436\u0434\u043e\u0433\u043e \u0438\u0437 \u043d\u0438\u0445.",
 "he": "\u05d4\u05e1\u05d1\u05e8 \u05d1\u05e7\u05e6\u05e8\u05d4 \u05de\u05d4 \u05d4\u05d4\u05d1\u05d3\u05dc \u05d1\u05d9\u05df \u05de\u05e0\u05d9\u05d4 \u05dc\u05d0\u05d2\u05e8\u05ea \u05d7\u05d5\u05d1, \u05d5\u05ea\u05df \u05d3\u05d5\u05d2\u05de\u05d4 \u05dc\u05db\u05dc \u05d0\u05d7\u05d3 \u05de\u05d4\u05dd.",
 "code": "Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs and returns the merged, sorted list of overlapping intervals. Put the final function in one python code block, no tests.",
}

PROMPTS.update({
 "de": "Schreibe eine kurze, freundliche Antwort auf die Anfrage eines Kunden, der wissen möchte, ob unser Büro am Freitag vor Weihnachten geöffnet ist. Wir schließen an diesem Tag um 13 Uhr.",
 "es": "Explica en tres frases por qué es importante hacer copias de seguridad de los datos y qué es la regla 3-2-1.",
 "math": "A train leaves at 9:40 and arrives at 13:05 after a 25 minute stop at a station on the way. How many minutes did it spend driving? Give the final number on the last line as 'Answer: <n>'.",
 "json": "Extract the fields from this text and return only a JSON object with keys customer, date, amount_eur (a number): 'On 14 March 2026 Dana Levi paid 1,250.50 euros for the annual licence.'",
 "sum": "Summarize in two sentences: The supplier delivered 200 chairs instead of 250, and 12 of them arrived damaged. The buyer asked for a refund of the missing and damaged chairs, and the supplier offered a credit note valid for one year instead. The buyer refused the credit note and insisted on a refund within 14 days.",
})

TESTS = """
assert merge_intervals([]) == []
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,2],[2,3]]) == [[1,3],[5,7]]
assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]
print('OK')
"""
res = {}
for name, text in PROMPTS.items():
    ids = tok([{"role": "user", "content": text}]); res[name] = {}
    for b in BON:
        rpc(srv, {"reset_session": True})
        cur = rpc(srv, {"prefill_sessions": [[0, 0, ids, True]], **popts})["tokens"][0]; got = [cur]; dts = []
        for i in range(N):
            if cur == EOS: break
            r = rpc(srv, {"decode_sessions": [[0, cur]], "residency_bonus": b, **base})
            if r.get("event") != "decoded_sessions": print("ERR", str(r)[:300], flush=True); break
            cur = r["tokens"][0]; got.append(cur); dts.append(r["elapsed_s"])
        m = detok(got); content = m.get("content", "") if isinstance(m, dict) else str(m); reasoning = m.get("reasoning_content", "") if isinstance(m, dict) else ""
        full = (reasoning or "") + "\n" + (content or "")
        words = re.findall(r"\w+", full.lower()); rep = 1 - len(set(zip(words, words[1:], words[2:]))) / max(1, len(words) - 2)
        row = {"tokens": len(got), "finished": got[-1] == EOS, "tok_s": round(len(dts) / sum(dts), 2) if dts else 0, "trigram_repeat": round(rep, 3), "content_chars": len(content or "")}
        if name == "code":
            blocks = re.findall(r"```(?:python)?\n(.*?)```", content or full, re.S)
            ok = False
            for blk in blocks[::-1]:
                try:
                    out = subprocess.run([sys.executable, "-I", "-c", blk + chr(10) + TESTS], capture_output=True, text=True, timeout=20)
                    ok = "OK" in out.stdout; break
                except Exception: pass
            row["code_tests_pass"] = ok
        c = content or ""
        if name == "math": row["check"] = "180" in c
        if name == "json":
            try:
                mm = re.search(r"\{.*\}", c, re.S); j = json.loads(mm.group(0)); row["check"] = (j.get("customer") == "Dana Levi" and abs(float(j.get("amount_eur", 0)) - 1250.5) < 0.01 and "2026" in str(j.get("date")) )
            except Exception: row["check"] = False
        if name == "sum": row["check"] = ("refund" in c.lower()) and ("credit" in c.lower()) and len(c) > 60
        if name == "de": row["check"] = ("13" in c) and any(w in c.lower() for w in ("freitag", "büro", "uhr"))
        if name == "es": row["check"] = ("3-2-1" in c or "tres copias" in c.lower()) and "copias" in c.lower()
        if name in ("en", "fr", "ru", "he"): row["check"] = bool(c.strip()) and got[-1] == EOS
        res[name][str(b)] = {**row, "reasoning": reasoning, "content": content}
        print(name, b, json.dumps(row, ensure_ascii=False), flush=True)
rpc(srv, {"reset_session": True})
json.dump(res, open(os.environ.get("OUT", "/data/workspace/bench/coherence.json"), "w"), ensure_ascii=False)
srv.stdin.close(); srv.wait(); print("LAB_DONE", flush=True)
