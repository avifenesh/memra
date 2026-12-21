import json, os, sys, base64, time, urllib.request
port = int(sys.argv[1]); img = sys.argv[2]
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        j = json.loads(r.read())
    return j, time.time() - t
def durl(f): return "data:image/png;base64," + base64.b64encode(open(os.path.join(img, f), "rb").read()).decode()
q = "Describe this image in one sentence."
sysmsg = {"role": "system", "content": "You are a careful assistant. " * 40}
def ask(f, max_tokens=60):
    m = [sysmsg, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(f)}}, {"type": "text", "text": q}]}]
    j, dt = post({"model": "qwen4", "messages": m, "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}})
    u = j.get("usage", {})
    return j["choices"][0]["message"]["content"], dt, u.get("prompt_tokens"), (u.get("prompt_tokens_details") or {}).get("cached_tokens")
for f in ["stop_sign.png", "chart.png", "stop_sign.png"]:
    t, dt, p, c = ask(f); print(f, round(dt, 2), "prompt", p, "cached", c, repr(t[:150]), flush=True)
# a long-context text request (> 128K positions needed) releases the tower; the next image request loads it again
body = {"model": "qwen4", "messages": [{"role": "user", "content": "Say OK."}], "temperature": 0, "max_tokens": 140000, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
t0 = time.time(); txt = ""
with urllib.request.urlopen(req, timeout=900) as r:
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            d = json.loads(line[6:])
            for ch in d.get("choices", []):
                txt += (ch.get("delta") or {}).get("content") or ""
print("long-context text (streamed)", round(time.time() - t0, 2), repr(txt[:60]), flush=True)
t, dt, p, c = ask("chart.png"); print("chart after release", round(dt, 2), "prompt", p, "cached", c, repr(t[:150]), flush=True)