import json, os, sys, base64, time, urllib.request, io
port = int(sys.argv[1]); img_dir = sys.argv[2]; out = sys.argv[3]; mode = sys.argv[4] if len(sys.argv) > 4 else "all"
URL = f"http://127.0.0.1:{port}"
def post(path, body, extra=None):
    h = {"content-type": "application/json"}
    if extra: h.update(extra)
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers=h)
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:600], time.time() - t
def b64(f): return base64.b64encode(open(os.path.join(img_dir, f), "rb").read()).decode()
def durl(f): return "data:image/png;base64," + b64(f)
cases = json.load(open(os.path.join(img_dir, "cases.json")))
res = {}
greedy = {"temperature": 0.0, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False}}
for c in cases:
    content = [{"type": "image_url", "image_url": {"url": durl(f)}} for f in c["images"]] + [{"type": "text", "text": c["question"]}]
    s, j, dt = post("/v1/chat/completions", {"model": "qwen4", "messages": [{"role": "user", "content": content}], **greedy})
    res["chat:" + c["name"]] = {"status": s, "s": round(dt, 2), "text": j["choices"][0]["message"]["content"] if s == 200 else j, "usage": j.get("usage") if s == 200 else None}
    print("chat", c["name"], s, round(dt, 2), repr(res["chat:" + c["name"]]["text"])[:300], flush=True)
if mode == "all":
    c = cases[2]
    s, j, dt = post("/v1/responses", {"model": "qwen4", "input": [{"role": "user", "content": [{"type": "input_image", "image_url": durl(c["images"][0])}, {"type": "input_text", "text": c["question"]}]}], "temperature": 0.0, "max_output_tokens": 96, "reasoning": {"effort": "none"}})
    txt = None
    if s == 200:
        txt = "".join(p.get("text", "") for o in j.get("output", []) if o.get("type") == "message" for p in o.get("content", []))
    res["responses:" + c["name"]] = {"status": s, "text": txt if s == 200 else j}
    print("responses", s, repr(txt if s == 200 else j)[:300], flush=True)
    c = cases[3]
    s, j, dt = post("/v1/messages", {"model": "qwen4", "max_tokens": 96, "temperature": 0.0, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(c["images"][0])}}, {"type": "text", "text": c["question"]}]}]},
        {"anthropic-version": "2023-06-01"})
    txt = "".join(b.get("text", "") for b in j.get("content", [])) if s == 200 else j
    res["anthropic:" + c["name"]] = {"status": s, "text": txt}
    print("anthropic", s, repr(txt)[:300], flush=True)
    # sampled, model card sampling (thinking mode default)
    for c in cases[:4]:
        content = [{"type": "image_url", "image_url": {"url": durl(f)}} for f in c["images"]] + [{"type": "text", "text": c["question"]}]
        s, j, dt = post("/v1/chat/completions", {"model": "qwen4", "messages": [{"role": "user", "content": content}], "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 1024, "seed": 3})
        msg = j["choices"][0]["message"] if s == 200 else {}
        res["sampled:" + c["name"]] = {"status": s, "text": msg.get("content") if s == 200 else j, "reasoning_chars": len(msg.get("reasoning_content") or msg.get("reasoning") or "") if s == 200 else 0, "usage": j.get("usage") if s == 200 else None}
        print("sampled", c["name"], s, repr(res["sampled:" + c["name"]]["text"])[:400], flush=True)
    # video: animated GIF built from the test images
    try:
        from PIL import Image
        frames = [Image.open(os.path.join(img_dir, f)).convert("RGB").resize((448, 320)) for f in ["stop_sign.png", "stop_sign.png", "chart.png", "chart.png"]]
        buf = io.BytesIO(); frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=1000, loop=0)
        vurl = "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()
        s, j, dt = post("/v1/chat/completions", {"model": "qwen4", "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": vurl}}, {"type": "text", "text": "Describe what happens in this video."}]}], **greedy})
        res["video"] = {"status": s, "text": j["choices"][0]["message"]["content"] if s == 200 else j, "usage": j.get("usage") if s == 200 else None}
        print("video", s, repr(res["video"]["text"])[:300], flush=True)
    except Exception as e:
        print("video error", e)
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)