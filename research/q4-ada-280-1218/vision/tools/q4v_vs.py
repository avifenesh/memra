import os, sys, json, numpy as np, torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from safetensors.torch import load_file
od = os.path.expanduser("~/q4/vision/out")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29561")
cfgj = json.load(open(os.path.expanduser("~/d2/models/qwen4-fp8/config.json")))
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
vc = Qwen3VLVisionConfig(**{k: v for k, v in cfgj["vision_config"].items() if k != "model_type"})
with set_current_vllm_config(VllmConfig()):
    init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="tcp://127.0.0.1:29561", backend="nccl")
    initialize_model_parallel(1, 1)
    torch.set_default_dtype(torch.bfloat16)
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
    with torch.device("cuda"):
        v = Qwen3_VisionTransformer(vc, norm_eps=1e-6, quant_config=None, prefix="visual")
    W = load_file(os.path.expanduser("~/q4/models/exl3-24gb-vision/outside.safetensors"))
    loaded = v.load_weights(((k[len("model.visual."):], t) for k, t in W.items()))
    print("loaded", len(loaded))
    v.eval()
    cap = {}
    def hook(name):
        def f(m, i, o):
            t = o[0] if isinstance(o, (tuple, list)) else o
            cap[name] = t.detach().float().cpu().numpy()
        return f
    v.blocks[0].register_forward_hook(hook("blk0")); v.blocks[-1].register_forward_hook(hook("post_blocks"))
    v.patch_embed.register_forward_hook(hook("patch_embed"))
    mem = {"stop_sign.png": 0, "cherry_blossom.png": 1, "chart.png": 2, "terminal.png": 3}
    for f, g in [("stop_sign.png", [1, 30, 40]), ("cherry_blossom.png", [1, 44, 32]), ("chart.png", [1, 30, 40]), ("terminal.png", [1, 32, 52])]:
        pix = torch.from_numpy(np.load(f"{od}/vllm_pix_{f}.npy")).cuda().to(torch.bfloat16)
        with torch.no_grad():
            o = v(pix, grid_thw=[g])
        o = o.float().cpu().numpy(); vv = np.load(f"{od}/vllm_vis_{f}.npy")
        c = (o * vv).sum(1) / (np.linalg.norm(o, axis=1) * np.linalg.norm(vv, axis=1))
        print(f, "standalone vs in-engine(double-normalized input) cos", round(float(c.mean()), 4))
        mv = np.fromfile(f"{od}/memra_vis_{mem[f]}.f32", dtype=np.float32).reshape(-1, 2048).astype(np.float64)
        o64 = o.astype(np.float64)
        cm = (mv * o64).sum(1) / (np.linalg.norm(mv, axis=1) * np.linalg.norm(o64, axis=1))
        print(f, "memra tower vs vLLM Qwen3_VisionTransformer (bf16): cos mean", round(float(cm.mean()), 5), "min", round(float(cm.min()), 5), "rel_l2", round(float(np.linalg.norm(mv - o64) / np.linalg.norm(o64)), 5), flush=True)
        np.save(f"{od}/vs_out_{f}.npy", o)
        meta = v.prepare_encoder_metadata([g])
        np.save(f"{od}/vs_pos_embeds.npy", meta["pos_embeds"].float().cpu().numpy())
        np.save(f"{od}/vs_cos.npy", meta["rotary_pos_emb_cos"].float().cpu().numpy())
        for k, a in cap.items(): np.save(f"{od}/vs_{k}.npy", a)
        print({k: a.shape for k, a in cap.items()}, meta["rotary_pos_emb_cos"].shape, meta["pos_embeds"].shape)