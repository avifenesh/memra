import json, os, sys, subprocess, math
import numpy as np
refs = json.load(open(sys.argv[1])); img_dir = sys.argv[2]; out = sys.argv[3]
binp = os.path.expanduser("~/q4/memra/target/release/qwen4exp_vision")
ck = os.path.expanduser("~/q4/models/exl3-24gb"); vd = os.path.expanduser("~/q4/models/exl3-24gb-vision")
lines = []
for i, r in enumerate(refs):
    imgs = [os.path.join(img_dir, f) for f in r["images"]]
    n = len(r["answer_ids"])
    lines.append({"name": r["name"] + ":greedy", "ids": r["prompt_ids"], "images": imgs, "limit": n, "topk": 20, "dump": os.path.expanduser(f"~/q4/vision/out/first_{i}.f32")})
    lines.append({"name": r["name"] + ":forced", "ids": r["prompt_ids"], "images": imgs, "force": r["answer_ids"], "topk": 5})
    if imgs:
        lines[-2]["dump_vision"] = os.path.expanduser(f"~/q4/vision/out/memra_vis_{i}.f32")
        lines.append({"name": r["name"] + ":flat", "ids": r["prompt_ids"], "images": imgs, "force": r["answer_ids"], "topk": 5, "flat": True})
p = subprocess.run([binp, ck, vd, "256"], input="\n".join(json.dumps(l) for l in lines) + "\n", capture_output=True, text=True)
if p.returncode != 0:
    print(p.stderr[-4000:]); sys.exit(1)
outs = {}
for l in p.stdout.splitlines():
    if l.startswith("{"):
        j = json.loads(l)
        if j.get("kind") == "case":
            outs[j["name"]] = j
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/d2/models/qwen4-fp8"), trust_remote_code=True)
rep = []
for i, r in enumerate(refs):
    g = outs[r["name"] + ":greedy"]; f = outs[r["name"] + ":forced"]
    first = np.fromfile(os.path.expanduser(f"~/q4/vision/out/first_{i}.f32"), dtype=np.float32).astype(np.float64)
    lse = first.max() + math.log(np.exp(first - first.max()).sum())
    lp = first - lse
    vtop = r["top"][0]
    vt = [t for t, _ in vtop]
    dmax = max(abs(lp[t] - v) for t, v in vtop)
    mtop = list(np.argsort(-first)[:20])
    # KL(vLLM || memra) over vLLM's top-20 (renormalized on that support)
    pv = np.array([math.exp(v) for _, v in vtop]); pv /= pv.sum()
    pm = np.array([math.exp(lp[t]) for t in vt]); pm /= pm.sum()
    kl = float((pv * np.log(pv / pm)).sum())
    agree = sum(1 for a, b in zip(f["argmax"], r["answer_ids"]) if a == b)
    mg = g["tokens"]; va = r["answer_ids"]
    div = next((k for k, (a, b) in enumerate(zip(mg, va)) if a != b), min(len(mg), len(va)))
    flat = outs.get(r["name"] + ":flat")
    flat_agree = f"{sum(1 for a, b in zip(flat['argmax'], va) if a == b)}/{len(va)}" if flat else None
    tower = None
    if len(r["images"]) == 1:
        mv = np.fromfile(os.path.expanduser(f"~/q4/vision/out/memra_vis_{i}.f32"), dtype=np.float32).reshape(-1, 2048).astype(np.float64)
        vv = np.load(os.path.expanduser(f"~/q4/vision/out/vllm_vis_{r['images'][0]}.npy")).astype(np.float64)
        if mv.shape == vv.shape:
            cos = (mv * vv).sum(1) / (np.linalg.norm(mv, axis=1) * np.linalg.norm(vv, axis=1))
            rel = np.linalg.norm(mv - vv) / np.linalg.norm(vv)
            tower = {"rows": int(mv.shape[0]), "cos_mean": round(float(cos.mean()), 5), "cos_min": round(float(cos.min()), 5), "rel_l2": round(float(rel), 5)}
        else:
            tower = {"shape_mismatch": [list(mv.shape), list(vv.shape)]}
    rep.append({"name": r["name"], "tower_vs_vllm": tower, "forced_top1_agree_flat_positions": flat_agree, "prompt": len(r["prompt_ids"]), "grids": g["grids"], "delta": g["delta"],
                "pads": sum(1 for t in r["prompt_ids"] if t in (248056, 248057)),
                "first_top1_vllm": vt[0], "first_top1_memra": int(mtop[0]), "first_top1_match": vt[0] == int(mtop[0]),
                "first_top20_overlap": len(set(vt) & set(int(x) for x in mtop)),
                "first_max_abs_dlogprob_on_vllm_top20": round(float(dmax), 4), "first_kl_top20": round(kl, 5),
                "forced_top1_agree": f"{agree}/{len(va)}", "greedy_first_divergence": div, "answer_len": len(va),
                "tower_ms": round(g["tower_ms"], 1), "prefill_ms": round(g["prefill_ms"], 1),
                "vllm_answer": r["answer"], "memra_answer": tok.decode(mg), "vllm_sampled": r.get("sampled")})
json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
for x in rep:
    print(json.dumps({k: v for k, v in x.items() if k not in ("vllm_answer", "memra_answer", "vllm_sampled")}))
    print("  vLLM :", repr(x["vllm_answer"][:300])); print("  memra:", repr(x["memra_answer"][:300]))