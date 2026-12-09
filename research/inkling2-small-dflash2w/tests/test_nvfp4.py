import torch

import nvfp4
from model import Drafter, DrafterConfig
from conftest import TINY


def test_e2m1_rounding_ties_to_even():
    a = torch.tensor([0.0, 0.25, 0.3, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.1, 7.0, 100.0])
    got = nvfp4.E2M1[nvfp4.round_e2m1(a)]
    assert got.tolist() == [0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 6.0]


def test_exact_roundtrip_for_representable_weights():
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 16, (32, 64), generator=g)
    codes[:, ::16] = 7                                     # each block reaches |6| -> block scale exact
    vals = nvfp4.E2M1[codes & 7] * (1 - 2 * (codes >> 3)).float()
    bscale = torch.tensor([0.5, 1.0, 2.0, 0.25]).repeat(32, 1)
    w = (vals.view(32, 4, 16) * bscale[..., None]).view(32, 64) * 0.01
    q = nvfp4.quantize(w)
    assert torch.allclose(nvfp4.dequantize(q), w, rtol=0, atol=1e-7)


def test_random_roundtrip_error_and_layout():
    torch.manual_seed(0)
    w = torch.randn(256, 1000) * 0.02                      # 1000 % 16 != 0 -> padding path
    w[3, 5] = 0.5                                          # outlier stretches the global scale
    w[7] = 0                                               # all-zero row
    q = nvfp4.quantize(w)
    assert q["codes"].shape == (256, 1008) and q["scale"].shape == (256, 63)
    assert q["scale"].dtype == torch.float8_e4m3fn and q["codes"].max() < 16
    dq = nvfp4.dequantize(q)
    assert dq.shape == w.shape and torch.all(dq[7] == 0)
    rel = ((dq - w).norm() / w.norm()).item()
    blocks = w[:, :992].reshape(256, -1, 16)
    print(f"nvfp4 gaussian rel-RMSE {rel:.4f}")
    assert 0.03 < rel < 0.12
    # error per element bounded by half a quantization step of its block
    step = q["scale"].float()[:, :62, None] * q["global"] * 2.0      # max E2M1 spacing (4->6)
    assert torch.all((dq[:, :992].reshape(256, -1, 16) - blocks).abs() <= step / 2 + 1e-6)


def test_pack_unpack():
    c = torch.randint(0, 16, (5, 32), dtype=torch.uint8)
    p = nvfp4.pack(c)
    assert p.shape == (5, 16) and torch.equal(p[0, 0] & 0xF, c[0, 0]) and torch.equal(nvfp4.unpack(p), c)


def test_export_roundtrip_matches_fake_quant(tmp_path):
    torch.manual_seed(0)
    m = Drafter(DrafterConfig(**{**TINY, "refine": True, "selector": True}))
    path = str(tmp_path / "d.safetensors")
    meta = nvfp4.export(m, path)
    sd, meta2 = nvfp4.load_export(path)
    assert meta2["block_size"] == 16 and "w_base" in meta["quantized"] and "w_z" in meta["quantized"]
    fq = Drafter(DrafterConfig(**{**TINY, "refine": True, "selector": True}))
    fq.load_state_dict(m.state_dict())
    stats = nvfp4.fake_quantize_model(fq)
    assert max(stats.values()) < 0.2
    ref = fq.state_dict()
    for k, v in sd.items():
        if v.is_floating_point():
            tol = 0 if k.removesuffix(".weight") in meta["quantized"] else 1e-2   # others went through bf16
            assert torch.allclose(v.float(), ref[k].float(), atol=tol, rtol=tol), k
        else:
            assert torch.equal(v, ref[k]), k
