"""Offline teacher-forced acceptance length (AL) of the drafter, bf16 and NVFP4.

For each sampled anchor p: draft K-1 tokens greedily in one block pass, compare
with the target greedy next tokens next[p..p+K-2]; AL = 1 + accepted prefix
(the +1 is the target's bonus token, so AL is tokens per verification step,
max = block_size). Slots after a position where the data left the greedy chain
(ids[p+k] != next[p+k-1]) are not counted.

--dspark-baseline: the unmodified shipped DSpark (mtp.safetensors + target embed / embed_norm /
unembed), full-vocab greedy with its Markov head; also reports AL without the Markov bias.
"""
from __future__ import annotations

import argparse
import copy
import json

import torch

import nvfp4
from data import BlockDataset, make_loader, to_device
from model import DrafterConfig, acceptance, build_model
from target_io import load_target_tensor


def _summary(als, accs):
    al, acc = torch.cat(als), torch.cat(accs)
    return {"AL": round(al.mean().item(), 4), "anchors": al.numel(),
            "slot_accept": [round(x, 4) for x in acc.mean(0).tolist()]}


@torch.no_grad()
def evaluate(model, data, batches=16, batch=2, seg_len=4096, anchors=64, seed=1234, device="cpu", bf16=True,
             taps_layout=None):
    c = model.cfg
    ds = BlockDataset(data, c.block_size, c.max_ctx_window, c.mask_token_id, seg_len, anchors, seed=seed,
                      num_samples=batches * batch, model_tap_layers=c.target_layer_ids, taps_layout=taps_layout,
                      min_context=c.min_context)
    was = model.training
    model.eval()
    dev = torch.device(device)
    dtype = torch.bfloat16 if bf16 else torch.float32
    als, accs, alt, oom, nvalid = [], [], {}, 0, 0
    t2d = getattr(model, "t2d", None)
    for b in make_loader(ds, batch):
        b = to_device(b, dev, dtype)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            out = model(b["feats"], b["doc"], b["anchors"], b["tokens"])
        d = model.draft(out, b["tokens"])
        al, acc = acceptance(d, b["labels"], b["chain_ok"], b["anchor_valid"])
        als.append(al.cpu())
        accs.append(acc.cpu())
        for name, dd in out.get("alt_drafts", {}).items():
            r = acceptance(dd, b["labels"], b["chain_ok"], b["anchor_valid"])
            alt.setdefault(name, ([], []))
            alt[name][0].append(r[0].cpu())
            alt[name][1].append(r[1].cpu())
        v = b["anchor_valid"][..., None].expand_as(b["labels"])
        if t2d is not None:
            oom += ((t2d[b["labels"]] < 0) & v).sum().item()
        nvalid += v.sum().item()
    model.train(was)
    res = _summary(als, accs)
    if t2d is not None:
        res["oom_label_rate"] = round(oom / max(nvalid, 1), 4)
    for name, (a_, c_) in alt.items():
        res[name] = _summary(a_, c_)
    return res


def load_drafter(ckpt, target=None, embed_name=None, device="cpu"):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = DrafterConfig.from_dict(ck["config"])
    m = build_model(cfg)
    m.load_state_dict(ck["model"])
    target = target or ck["args"].get("target")
    emb, _ = load_target_tensor(target, "embed", embed_name or ck["args"].get("embed_name"),
                                expect_shape=(cfg.vocab_size, cfg.target_hidden))
    m.set_embedding(emb.to(device, torch.bfloat16 if device != "cpu" else torch.float32))
    return m.to(device), ck


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", default=None, help="target checkpoint (embedding); default: the one used in training")
    ap.add_argument("--embed-name", default=None)
    ap.add_argument("--dspark-baseline", action="store_true", help="evaluate the shipped DSpark instead of --ckpt")
    ap.add_argument("--mtp", default=None, help="mtp.safetensors (default <target>/mtp.safetensors)")
    ap.add_argument("--lm-head-name", default=None)
    ap.add_argument("--embed-norm-name", default=None)
    ap.add_argument("--global-ctx", type=int, default=0,
                    help="dspark: context rows of the global layer (0 = sliding window as oMLX)")
    ap.add_argument("--taps-layout", default=None, help="shard tap slots in model tap order (default: auto)")
    ap.add_argument("--batches", type=int, default=32)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seg-len", type=int, default=4096)
    ap.add_argument("--anchors", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--nvfp4", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    kw = dict(batches=a.batches, batch=a.batch, seg_len=a.seg_len, anchors=a.anchors, seed=a.seed,
              device=a.device, bf16=a.bf16, taps_layout=a.taps_layout)
    if a.dspark_baseline:
        from dspark import dspark_config, load_dspark, mtp_path
        if not a.target:
            raise SystemExit("--dspark-baseline needs --target")
        cfg = dspark_config(a.target, arch="dspark", global_ctx=a.global_ctx)
        names = {"embed": a.embed_name, "lm_head": a.lm_head_name, "embed_norm": a.embed_norm_name}
        m = load_dspark(mtp_path(a.mtp or a.target), a.target, a.device,
                        torch.bfloat16 if a.bf16 else torch.float32, cfg=cfg, names=names)
        res = {"dspark": evaluate(m, a.data, **kw), "config": {"global_ctx": a.global_ctx,
                                                               "ctx_window": cfg.ctx_window}}
        print(json.dumps(res))
        return res
    if not a.ckpt:
        raise SystemExit("--ckpt is required (or --dspark-baseline)")
    m, ck = load_drafter(a.ckpt, a.target, a.embed_name, a.device)
    if a.taps_layout is None:
        kw["taps_layout"] = ck["args"].get("taps_layout")
    res = {"bf16" if a.bf16 else "fp32": evaluate(m, a.data, **kw)}
    if a.nvfp4:
        emb, m.embed = m.embed, None          # do not deep-copy the frozen [V, Ht] embedding
        q = copy.deepcopy(m)
        m.embed = emb
        q.set_embedding(emb)
        err = nvfp4.fake_quantize_model(q)
        res["nvfp4"] = evaluate(q, a.data, **kw)
        res["nvfp4"]["weight_rel_rmse_mean"] = round(sum(err.values()) / len(err), 5)
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
