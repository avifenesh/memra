import json, os, sys, subprocess, math
import numpy as np, torch
refs = json.load(open(sys.argv[1])); img_dir = sys.argv[2]
od = os.path.expanduser("~/q4/vision/out")
binp = os.path.expanduser("~/q4/memra/target/release/qwen4exp_vision")
ck = os.path.expanduser("~/q4/models/exl3-24gb"); vd = os.path.expanduser("~/q4/models/exl3-24gb-vision")
lines = []
for i, r in enumerate(refs):
    imgs = [os.path.join(img_dir, f) for f in r["images"]]
    base = {"ids": r["prompt_ids"], "images": imgs, "force": r["answer_ids"], "topk": 1}
    lines.append({**base, "name": f"{i}:mrope", "dump_all": f"{od}/all_{i}_mrope.f32", "dump_pos": f"{od}/pos_{i}.u32"})
    if imgs:
        lines.append({**base, "name": f"{i}:flat", "flat": True, "dump_all": f"{od}/all_{i}_flat.f32"})
p = subprocess.run([binp, ck, vd, "256"], input="\n".join(json.dumps(l) for l in lines) + "\n", capture_output=True, text=True)
if p.returncode: print(p.stderr[-3000:]); sys.exit(1)
from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration as Q
from types import SimpleNamespace as NS
cfg = NS(video_token_id=248057, image_token_id=248056, vision_start_token_id=248053, vision_end_token_id=248054, vision_config=NS(spatial_merge_size=2))
def vllm_pos(ids, grids):
    feats = []; i = 0; k = 0
    while i < len(ids):
        if ids[i] == 248056:
            j = i
            while j < len(ids) and ids[j] == 248056: j += 1
            gh, gw = grids[k]; k += 1
            feats.append(NS(modality="image", mm_position=NS(offset=i), data={"image_grid_thw": NS(data=torch.tensor([1, gh, gw]))}))
            i = j
        else:
            i += 1
    pos, delta = Q._get_mrope_input_positions(input_tokens=list(ids), mm_features=feats, config=cfg)
    return pos.numpy().T, int(delta)
V = None
def kl_steps(path, r):
    a = np.fromfile(path, dtype=np.float32).reshape(len(r["answer_ids"]), -1).astype(np.float64)
    out = []
    for s, top in enumerate(r["top"]):
        row = a[s]; lse = row.max() + math.log(np.exp(row - row.max()).sum()); lq = row - lse
        ids = [t for t, _ in top]; lp = np.array([v for _, v in top])
        pv = np.exp(lp)
        out.append(float((pv * (lp - lq[ids])).sum()))   # KL over vLLM's top-20 mass
    return np.array(out)
grid_of = {}
for l in p.stdout.splitlines():
    if l.startswith("{"):
        j = json.loads(l)
        if j.get("kind") == "case": grid_of[j["name"]] = j["grids"]
rep = []
for i, r in enumerate(refs):
    k3 = kl_steps(f"{od}/all_{i}_mrope.f32", r)
    row = {"name": r["name"], "steps": len(k3), "kl_mrope_mean": round(float(k3.mean()), 4), "kl_mrope_median": round(float(np.median(k3)), 4)}
    if r["images"]:
        kf = kl_steps(f"{od}/all_{i}_flat.f32", r)
        row.update({"kl_flat_mean": round(float(kf.mean()), 4), "kl_flat_median": round(float(np.median(kf)), 4),
                    "steps_mrope_closer": int((k3 < kf).sum())})
        raw = np.fromfile(f"{od}/pos_{i}.u32", dtype=np.uint8)
        pos = raw[:-8].view(np.uint32).reshape(-1, 3); delta = int(raw[-8:].view(np.int64)[0])
        vp, vd_ = vllm_pos(r["prompt_ids"], grid_of[f"{i}:mrope"])
        row.update({"positions_equal_vllm": bool(pos.shape == vp.shape and (pos == vp).all()), "delta": delta, "delta_vllm": vd_})
    rep.append(row); print(json.dumps(row), flush=True)
json.dump(rep, open(f"{od}/kl.json", "w"), indent=1)