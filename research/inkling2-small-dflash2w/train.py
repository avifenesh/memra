"""Train the DFlash2-W drafter (--arch dflash2w) or the DSpark-seeded DFlash2-W (--arch dspark_w).

AdamW (plain torch, fp32 states), lr warmup (4%) + cosine, bf16 autocast,
optional gradient checkpointing, save/resume from <out>/last.pt.
dspark_w: trunk loaded from mtp.safetensors (--mtp), readout from svd_init (--init),
optional --freeze-trunk-steps N (readout only for the first N steps) and --trunk-lr-mult.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from data import BlockDataset, make_loader, to_device
from model import DrafterConfig, build_model, compute_loss
from target_io import load_target_tensor


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="dir of training shards")
    ap.add_argument("--arch", choices=["dflash2w", "dspark_w"], default="dflash2w")
    ap.add_argument("--mtp", default=None, help="dspark_w: mtp.safetensors (default <target>/mtp.safetensors)")
    ap.add_argument("--taps-layout", default=None,
                    help="shard tap slots in model tap order, e.g. 0,3,6,7 (default: shard metadata / auto)")
    ap.add_argument("--embed-norm-name", default=None, help="dspark_w: explicit target embed_norm tensor name")
    ap.add_argument("--freeze-trunk-steps", type=int, default=0, help="dspark_w: train only the readout for N steps")
    ap.add_argument("--trunk-lr-mult", type=float, default=1.0, help="dspark_w: lr multiplier of the DSpark trunk")
    ap.add_argument("--eval-at-start", action="store_true", help="run the eval once before the first step")
    ap.add_argument("--target", required=True, help="target checkpoint (dir / index json / safetensors) for the embedding")
    ap.add_argument("--embed-name", default=None, help="explicit embedding tensor name (default: pattern search)")
    ap.add_argument("--init", default=None, help="svd_init.py output (masked vocab + W_base)")
    ap.add_argument("--wz-init", choices=["pinv", "orth"], default="pinv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="JSON file or JSON string overriding DrafterConfig fields")
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--selector", action="store_true")
    ap.add_argument("--no-conv", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=2, help="segments per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seg-len", type=int, default=4096)
    ap.add_argument("--anchors", type=int, default=64, help="blocks per segment")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.04)
    ap.add_argument("--min-lr-frac", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--alpha-start", type=float, default=1.0)
    ap.add_argument("--alpha-end", type=float, default=0.3)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=torch.cuda.is_available())
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--embed-device", default=None, help="where the frozen [V,Ht] embedding lives (cpu saves 1.85 GB GPU)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-data", default=None)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def build_config(a, saved=None):
    if saved is not None:
        return DrafterConfig.from_dict(saved)
    if a.arch == "dspark_w":
        from dspark import dspark_config
        d = dspark_config(a.target, arch="dspark_w").to_dict()
    else:
        d = DrafterConfig().to_dict()
    if a.config:
        d.update(json.load(open(a.config)) if os.path.exists(a.config) else json.loads(a.config))
    if a.refine:
        d["refine"] = True
    if a.selector:
        d["selector"] = True
    if a.no_conv:
        d["conv"] = False
    return DrafterConfig.from_dict(d)


def lr_lambda(steps, warmup_frac, min_frac):
    warm = max(1, int(round(steps * warmup_frac)))

    def f(s):
        if s < warm:
            return (s + 1) / warm
        t = min(1.0, (s - warm) / max(1, steps - warm))
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def save(path, model, opt, sched, step, a, metrics):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                "config": model.cfg.to_dict(), "args": vars(a), "metrics": metrics}, tmp)
    os.replace(tmp, path)


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last.pt")
    ck = torch.load(last, map_location="cpu", weights_only=False) if a.resume and os.path.exists(last) else None
    torch.manual_seed(a.seed + (ck["step"] if ck else 0))
    dev = torch.device(a.device)
    cfg = build_config(a, ck["config"] if ck else None)
    model = build_model(cfg)
    emb_dev = a.embed_device or a.device
    emb, emb_name = load_target_tensor(a.target, "embed", a.embed_name, expect_shape=(cfg.vocab_size, cfg.target_hidden))
    model.set_embedding(emb.to(emb_dev, torch.bfloat16 if a.bf16 else torch.float32))
    dspark = cfg.arch == "dspark_w"
    if ck:
        model.load_state_dict(ck["model"])
    else:
        if dspark:
            from dspark import load_mtp, mtp_path
            en, _ = load_target_tensor(a.target, "embed_norm", a.embed_norm_name, expect_shape=(cfg.hidden,))
            model.set_embed_norm(en.float())
            rep = load_mtp(model, mtp_path(a.mtp or a.target))
            print(json.dumps({"mtp_loaded": len(rep["mapped"]), "mtp_dropped": rep["dropped"]}))
        if a.init:
            model.load_svd_init(a.init, a.wz_init)
        elif dspark:
            print("WARNING: dspark_w without --init: random readout and identity vocab", flush=True)
    model.to(dev)
    model.grad_ckpt = a.grad_ckpt
    trunk_ids = {id(p) for p in model.trunk_parameters()} if dspark else set()
    groups = {}                      # (decay?, trunk?) -> params; the group set depends only on the model
    for n, p in model.named_parameters():
        nodecay = p.ndim < 2 or n.endswith(".base") or n in ("mask_embed", "fuse_weight")
        groups.setdefault((not nodecay, id(p) in trunk_ids), []).append(p)
    opt = torch.optim.AdamW([{"params": ps, "weight_decay": a.wd if decay else 0.0,
                              "lr": a.lr * (a.trunk_lr_mult if trunk else 1.0)}
                             for (decay, trunk), ps in sorted(groups.items())],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=dev.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.steps, a.warmup_frac, a.min_lr_frac))
    step = 0
    if ck:
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = ck["step"]
    ds = BlockDataset(a.data, cfg.block_size, cfg.max_ctx_window, cfg.mask_token_id, a.seg_len, a.anchors,
                      seed=a.seed + step, model_tap_layers=cfg.target_layer_ids, taps_layout=a.taps_layout,
                      min_context=cfg.min_context)
    it = iter(make_loader(ds, a.batch, a.workers))
    fdt = torch.bfloat16 if a.bf16 else torch.float32
    logf = open(os.path.join(a.out, "log.jsonl"), "a")
    n_params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"params": n_params, "embed": emb_name, "resumed_step": step, "config": cfg.to_dict()}))
    metrics, t0, blocks = {}, time.time(), 0
    ev_kw = dict(batch=a.batch, seg_len=a.seg_len, anchors=a.anchors, device=a.device, bf16=a.bf16,
                 taps_layout=a.taps_layout)
    if a.eval_data and a.eval_at_start:
        from eval_accept import evaluate
        ev = evaluate(model, a.eval_data, a.eval_batches, **ev_kw)
        print(json.dumps({"step": step, "eval": ev}), flush=True)
        logf.write(json.dumps({"step": step, "eval": ev}) + "\n")
    model.train()

    def set_trunk_trainable(flag):
        for p in model.trunk_parameters():
            p.requires_grad_(flag)

    frozen = dspark and step < a.freeze_trunk_steps
    if frozen:
        set_trunk_trainable(False)
    while step < a.steps:
        if frozen and step >= a.freeze_trunk_steps:
            set_trunk_trainable(True)
            frozen = False
        alpha = a.alpha_start + (a.alpha_end - a.alpha_start) * min(1.0, step / max(1, a.steps - 1))
        agg = {}
        for _ in range(a.grad_accum):
            b = to_device(next(it), dev, fdt)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
                out = model(b["feats"], b["doc"], b["anchors"], b["tokens"])
            loss, m = compute_loss(model, out, b, alpha)
            (loss / a.grad_accum).backward()
            blocks += b["anchor_valid"].sum().item()
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v / a.grad_accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        metrics = {"step": step, "lr": sched.get_last_lr()[0], "alpha": round(alpha, 4), "grad_norm": gn.item(), **agg}
        if dspark:
            metrics["trunk_frozen"] = frozen
        if step % a.log_every == 0 or step == a.steps:
            metrics["blocks_per_s"] = round(blocks / (time.time() - t0), 1)
            t0, blocks = time.time(), 0
            print(json.dumps(metrics), flush=True)
            logf.write(json.dumps(metrics) + "\n")
            logf.flush()
        if a.eval_data and a.eval_every and step % a.eval_every == 0:
            from eval_accept import evaluate
            ev = evaluate(model, a.eval_data, a.eval_batches, **ev_kw)
            print(json.dumps({"step": step, "eval": ev}), flush=True)
            logf.write(json.dumps({"step": step, "eval": ev}) + "\n")
        if step % a.save_every == 0 or step == a.steps:
            save(last, model, opt, sched, step, a, metrics)
    logf.close()
    return metrics


if __name__ == "__main__":
    main()
