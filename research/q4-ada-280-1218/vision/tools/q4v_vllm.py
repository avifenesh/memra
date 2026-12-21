import json, os, sys, math
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from PIL import Image
from vllm import LLM, SamplingParams

img_dir, out_path = sys.argv[1], sys.argv[2]
cases = json.load(open(os.path.join(img_dir, "cases.json")))
tmpl = open(os.path.expanduser("~/q4/models/exl3-24gb/chat_template.jinja")).read()
llm = LLM(model=os.path.expanduser("~/d2/models/qwen4-fp8"), max_model_len=16384,
          gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.80")),
          limit_mm_per_prompt={"image": 4, "video": 0}, trust_remote_code=True,
          enforce_eager=True, enable_prefix_caching=False)
tok = llm.get_tokenizer()
res = []
for c in cases:
    imgs = [Image.open(os.path.join(img_dir, f)).convert("RGB") for f in c["images"]]
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": c["question"]}]
    msgs = [{"role": "user", "content": content}]
    ids = tok.apply_chat_template(msgs, chat_template=tmpl, add_generation_prompt=True,
                                  enable_thinking=False, tokenize=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    inp = {"prompt_token_ids": list(ids)}
    if imgs:
        inp["multi_modal_data"] = {"image": imgs if len(imgs) > 1 else imgs[0]}
    g = llm.generate([inp], SamplingParams(temperature=0.0, max_tokens=c.get("max_tokens", 96), logprobs=20), use_tqdm=False)[0]
    o = g.outputs[0]
    steps = []
    for lp in (o.logprobs or []):
        steps.append(sorted([[int(k), float(v.logprob)] for k, v in lp.items()], key=lambda x: -x[1]))
    s = llm.generate([inp], SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=c.get("max_tokens", 96), seed=7), use_tqdm=False)[0]
    res.append({"name": c["name"], "rendered_ids": list(ids), "prompt_ids": list(g.prompt_token_ids),
                "answer_ids": list(o.token_ids), "answer": o.text, "top": steps,
                "sampled": s.outputs[0].text, "images": c["images"], "question": c["question"]})
    print(c["name"], len(g.prompt_token_ids), repr(o.text[:200]), flush=True)
json.dump(res, open(out_path, "w"))