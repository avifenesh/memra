import json
import os

import torch
from safetensors.torch import save_file

import check_mtp
import eval_accept
import nvfp4
import svd_init
import train
from conftest import TINY, make_data
from dspark import DSPARK_TAP_LAYERS, DSpark, dspark_config

MTP_CFG = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
           "head_dim": 16, "intermediate_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 1e6, "local_layer_ids": [0],
           "sliding_window_size": 33, "block_size": 8, "markov_rank": 16, "markov_head_type": "rnn_hidden",
           "target_layer_ids": DSPARK_TAP_LAYERS}


def make_dspark_target(d):
    """Tiny Inkling-like checkpoint: config.json with mtp_config, indexed embed/unembed/embed_norm, mtp.safetensors."""
    os.makedirs(d, exist_ok=True)
    V, H = 1000, 64
    json.dump({"model_type": "inkling2", "mtp_config": MTP_CFG,
               "text_config": {"vocab_size": V, "unpadded_vocab_size": 990, "final_logit_softcapping": 30.0,
                               "hidden_size": H}}, open(os.path.join(d, "config.json"), "w"))
    g = torch.Generator().manual_seed(5)
    t = {"model.llm.embed.weight": torch.randn(V, H, generator=g).bfloat16(),
         "model.llm.unembed.weight": (torch.randn(V, 16, generator=g) @ torch.randn(16, H, generator=g) / 4).bfloat16(),
         "model.llm.embed_norm.weight": (1 + 0.1 * torch.randn(H, generator=g)).bfloat16()}
    save_file(t, os.path.join(d, "model-00001-of-00001.safetensors"))
    json.dump({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in t}},
              open(os.path.join(d, "model.safetensors.index.json"), "w"))
    torch.manual_seed(5)
    m = DSpark(dspark_config(d, arch="dspark"))
    with torch.no_grad():
        m.mask_embed.normal_(0, 0.1)
        m.fuse_weight.normal_()
    save_file({k: v.bfloat16().contiguous() for k, v in m.state_dict().items()}, os.path.join(d, "mtp.safetensors"))
    return d


def read_log(out):
    return [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]


def test_dspark_w_train_eval_baseline_export(tmp_path):
    tgt = make_dspark_target(str(tmp_path / "target"))
    assert check_mtp.main(["--target", tgt, "--show-fuse", "--list"]) == 0
    data = make_data(str(tmp_path / "d8"), shards=2, n=600, fp8=True, soft=True, seed=0, n_taps=8,
                     tap_layers=DSPARK_TAP_LAYERS)
    ev = make_data(str(tmp_path / "e8"), shards=1, n=400, fp8=True, soft=False, seed=2, n_taps=8,
                   tap_layers=DSPARK_TAP_LAYERS)
    init = str(tmp_path / "init.safetensors")
    svd_init.main(["--target", tgt, "--data", data, "--out", init, "--n", "256", "--rank", "32",
                   "--vocab-size", "1000", "--target-hidden", "64", "--mask-token-id", "999"])
    out = str(tmp_path / "run")
    common = ["--arch", "dspark_w", "--data", data, "--target", tgt, "--out", out,
              "--config", json.dumps({"draft_vocab": 256, "base_rank": 32, "mask_token_id": 999}),
              "--batch", "4", "--seg-len", "64", "--anchors", "8", "--lr", "1e-2", "--workers", "0", "--no-bf16",
              "--log-every", "10", "--save-every", "100", "--eval-data", ev, "--eval-batches", "4"]
    train.main(common + ["--init", init, "--steps", "300", "--freeze-trunk-steps", "20", "--trunk-lr-mult", "0.3",
                         "--eval-at-start", "--grad-ckpt"])
    log = read_log(out)
    ev0 = log[0]["eval"]
    steps = [l for l in log if "loss" in l]
    assert steps[0]["trunk_frozen"] and steps[1]["trunk_frozen"] and not steps[-1]["trunk_frozen"]
    assert steps[-1]["step"] == 300 and steps[-1]["loss"] < 0.7 * steps[0]["loss"], (steps[0]["loss"], steps[-1]["loss"])
    kw = ["--data", ev, "--batches", "4", "--batch", "4", "--seg-len", "64", "--anchors", "8", "--device", "cpu"]
    res = eval_accept.main(["--ckpt", os.path.join(out, "last.pt")] + kw)
    print("dspark_w AL at start", ev0["AL"], "after", res)
    assert res["bf16"]["AL"] > max(1.2, ev0["AL"]) and 1.0 <= res["nvfp4"]["AL"] <= 8.0
    base = eval_accept.main(["--dspark-baseline", "--target", tgt] + kw)["dspark"]
    assert base["anchors"] > 0 and 1.0 <= base["AL"] <= 8.0 and "no_markov" in base and len(base["slot_accept"]) == 7
    base_g = eval_accept.main(["--dspark-baseline", "--target", tgt, "--global-ctx", "48", "--no-bf16"] + kw)
    assert base_g["config"]["global_ctx"] == 48
    train.main(common + ["--steps", "305", "--resume"])
    assert read_log(out)[-1]["step"] == 305
    nvfp4.main(["--ckpt", os.path.join(out, "last.pt"), "--out", str(tmp_path / "w.nvfp4.safetensors")])
    assert os.path.exists(str(tmp_path / "w.nvfp4.safetensors.json"))


def test_dflash2w_reads_8_tap_shards(world, tmp_path):
    """The 4-tap DFlash2-W picks layers [5,23,41,48] = slots [0,3,6,7] out of 8-tap shards."""
    d8 = make_data(str(tmp_path / "d8"), shards=1, n=400, fp8=True, soft=False, seed=0, n_taps=8)
    out = str(tmp_path / "run")
    m = train.main(["--data", d8, "--target", world["target"], "--out", out, "--config", json.dumps(TINY),
                    "--steps", "2", "--batch", "2", "--seg-len", "64", "--anchors", "4", "--workers", "0",
                    "--no-bf16", "--log-every", "1"])
    assert m["step"] == 2
    m = train.main(["--data", d8, "--target", world["target"], "--out", str(tmp_path / "run2"), "--config",
                    json.dumps(TINY), "--steps", "1", "--batch", "2", "--seg-len", "64", "--anchors", "4",
                    "--workers", "0", "--no-bf16", "--taps-layout", "1,2,4,5"])
    assert m["step"] == 1
