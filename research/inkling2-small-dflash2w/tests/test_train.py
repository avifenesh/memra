import json
import os

import eval_accept
import nvfp4
import svd_init
import train
from conftest import TINY


def read_log(out):
    return [json.loads(l) for l in open(os.path.join(out, "log.jsonl")) if '"loss"' in l]


def test_train_eval_resume_export(world, tmp_path):
    init = str(tmp_path / "init.safetensors")
    svd_init.main(["--target", world["target"], "--data", world["data"], "--out", init, "--n", "256", "--rank", "32",
                   "--vocab-size", "1000", "--target-hidden", "64", "--mask-token-id", "999"])
    out = str(tmp_path / "run")
    common = ["--data", world["data"], "--target", world["target"], "--out", out, "--config", json.dumps(TINY),
              "--batch", "4", "--seg-len", "64", "--anchors", "8", "--lr", "1e-2", "--workers", "0", "--no-bf16",
              "--log-every", "25", "--save-every", "100"]
    ev_kw = ["--data", world["eval"], "--batches", "8", "--batch", "4", "--seg-len", "64", "--anchors", "8",
             "--device", "cpu"]
    train.main(common + ["--init", init, "--steps", "1"])
    al0 = eval_accept.main(["--ckpt", os.path.join(out, "last.pt"), "--no-nvfp4", "--no-bf16"] + ev_kw)["fp32"]["AL"]
    os.remove(os.path.join(out, "last.pt")), os.remove(os.path.join(out, "log.jsonl"))
    train.main(common + ["--init", init, "--steps", "600"])
    log = read_log(out)
    assert log[-1]["step"] == 600
    assert log[-1]["loss"] < 0.5 * log[0]["loss"], (log[0]["loss"], log[-1]["loss"])
    res = eval_accept.main(["--ckpt", os.path.join(out, "last.pt")] + ev_kw)
    print("AL untrained", al0, "trained", res)
    assert al0 < 1.2 and res["bf16"]["AL"] > 1.6
    assert 0 < res["bf16"]["oom_label_rate"] < 0.2          # some label ids fall outside the 256-id draft vocab
    assert abs(res["nvfp4"]["AL"] - res["bf16"]["AL"]) < 0.5
    # resume continues from step 600
    train.main(common + ["--steps", "610", "--resume"])
    assert read_log(out)[-1]["step"] == 610
    meta = nvfp4.main(["--ckpt", os.path.join(out, "last.pt"), "--out", str(tmp_path / "d.nvfp4.safetensors")])
    assert os.path.exists(str(tmp_path / "d.nvfp4.safetensors.json"))


def test_train_refine_selector_ckpt(world, tmp_path):
    out = str(tmp_path / "run2")
    m = train.main(["--data", world["data"], "--target", world["target"], "--out", out, "--config", json.dumps(TINY),
                    "--refine", "--selector", "--grad-ckpt", "--steps", "6", "--batch", "2", "--seg-len", "64",
                    "--anchors", "4", "--workers", "0", "--bf16", "--log-every", "3", "--grad-accum", "2"])
    assert m["step"] == 6 and "loss_refined" in m and "loss_selector" in m and m["alpha"] < 1.0
    res = eval_accept.main(["--ckpt", os.path.join(out, "last.pt"), "--data", world["data_bf16"], "--batches", "2",
                            "--batch", "2", "--seg-len", "64", "--anchors", "4", "--device", "cpu"])
    assert 1.0 <= res["nvfp4"]["AL"] <= 8.0
