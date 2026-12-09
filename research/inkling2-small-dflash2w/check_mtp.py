"""Header-only census of mtp.safetensors (+ the target tensors DSpark reads) against dspark.py.

Reads safetensors headers only (no weight bytes; --show-fuse reads the 48 fuse_weight values).
Maps every mtp tensor to a DSpark module parameter (shape-checked), lists what DSparkW (arch
dspark_w) drops (the Markov head), and finds the target embed / unembed / embed_norm.
Exit status 1 on any missing / unexpected / mis-shaped tensor.

  python check_mtp.py --target /path/Inkling-2-Small [--mtp /path/mtp.safetensors] [--show-fuse] [--list]
"""
from __future__ import annotations

import argparse
import json
import sys

import torch
from safetensors import safe_open

from dspark import DSpark, DSparkW, dspark_config, map_mtp, mtp_header, mtp_path, read_target_config
from target_io import find_tensor


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="target checkpoint dir (config.json, index, mtp.safetensors)")
    ap.add_argument("--mtp", default=None)
    ap.add_argument("--show-fuse", action="store_true", help="print softmax(fuse_weight) rows (reads 1 small tensor)")
    ap.add_argument("--list", action="store_true", help="print every name -> parameter line")
    a = ap.parse_args(argv)
    path = mtp_path(a.mtp or a.target)
    tc = read_target_config(a.target) or {}
    cfg = dspark_config(a.target, arch="dspark")
    hdr = mtp_header(path)
    with torch.device("meta"):
        full, w = DSpark(cfg), DSparkW(dspark_config(a.target, arch="dspark_w",
                                                             draft_vocab=min(32768, cfg.vocab_size)))
    mf, mw = map_mtp(full, hdr), map_mtp(w, hdr)
    numel = sum(int(torch.Size(s).numel()) for _, s, _ in hdr.values())
    dtypes = sorted({d for _, _, d in hdr.values()})
    rep = {"mtp": path, "tensors": len(hdr), "params": numel, "dtypes": dtypes,
           "mtp_config": tc.get("mtp_config"), "config_used": {k: v for k, v in cfg.to_dict().items() if k in (
               "hidden", "layers", "heads", "kv_heads", "head_dim", "intermediate", "rope_theta", "local_layer_ids",
               "sliding_window", "block_size", "markov_rank", "target_layer_ids", "vocab_size", "unpadded_vocab_size",
               "logit_softcap")},
           "dspark": {"mapped": len(mf["mapped"]), "missing": mf["missing"], "unexpected_or_mismatch": mf["shape_mismatch"]},
           "dspark_w": {"mapped": len(mw["mapped"]), "dropped (markov head)": mw["dropped"], "missing": mw["missing"],
                        "unexpected_or_mismatch": mw["shape_mismatch"]}}
    fw = hdr.get("fuse_weight")
    if fw:
        rep["fuse_weight"] = {"shape": fw[1], "reading": f"rows 0..{cfg.layers - 1} = layer i tap mixture, "
                              f"row {cfg.layers} = Markov head; columns = taps {cfg.target_layer_ids}",
                              "consistent": fw[1] == (cfg.layers + 1, cfg.n_taps)}
    tgt = {}
    for kind, shape in (("embed", (cfg.vocab_size, cfg.hidden)), ("lm_head", (cfg.vocab_size, cfg.hidden)),
                        ("embed_norm", (cfg.hidden,))):
        try:
            name, f = find_tensor(a.target, kind)
            with safe_open(f, "pt") as h:
                s = h.get_slice(name)
                got = tuple(s.get_shape())
                tgt[kind] = {"name": name, "shape": got, "dtype": s.get_dtype(), "ok": got == shape}
        except (KeyError, ValueError) as e:
            tgt[kind] = {"error": str(e)}
    rep["target"] = tgt
    if a.show_fuse and fw:
        with safe_open(path, "pt") as h:
            f = h.get_tensor(fw[0]).float()
        rep["softmax_fuse_weight"] = [[round(x, 4) for x in r] for r in torch.softmax(f, -1).tolist()]
    if a.list:
        for k, (orig, shape, dt) in sorted(hdr.items()):
            print(f"{orig:60s} {str(list(shape)):18s} {dt:6s} -> {mf['mapped'].get(orig, 'UNMAPPED')}")
    print(json.dumps(rep, indent=1, default=str))
    ok = (not mf["missing"] and not mf["shape_mismatch"] and not mw["missing"] and not mw["shape_mismatch"]
          and all(v.get("ok") for v in tgt.values()) and (fw is None or rep["fuse_weight"]["consistent"]))
    print("CENSUS", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
