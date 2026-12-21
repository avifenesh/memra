import json, os, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/d2/models/qwen4-fp8"), trust_remote_code=True)
tmpl = open(os.path.expanduser("~/q4/models/exl3-24gb/chat_template.jinja")).read()
doc = open(os.path.expanduser("~/q4/memra/docs/SERVING.md")).read()[:14000]
out = []
for name, q in [("short", "Name three primary colors and one fact about each."), ("long", "Summarize the following document in five bullet points.\n\n" + doc)]:
    ids = tok.apply_chat_template([{"role": "user", "content": q}], chat_template=tmpl, add_generation_prompt=True, enable_thinking=False, tokenize=True)
    if isinstance(ids, dict): ids = ids["input_ids"]
    ids = list(ids)
    out.append({"name": name, "ids": ids, "limit": 128})
    out.append({"name": name + "-score", "ids": ids, "limit": 1, "score": {"from": max(1, len(ids) - 200), "chunk": 1, "out": os.path.expanduser(f"~/q4/vision/out/score_{name}_ARM.f32")}})
    print(name, len(ids), file=sys.stderr)
for o in out: print(json.dumps(o))