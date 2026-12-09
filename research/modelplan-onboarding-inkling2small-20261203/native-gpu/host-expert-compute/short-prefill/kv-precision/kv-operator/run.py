"""Validate and time both equal-footprint cache layouts on two captured queries."""

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "results" / HERE.name
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(ROOT / "engine/mel-runtime-py313/deps"))


def write(name, value):
    path = OUT / (name + ".json")
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_capture(name, library):
    import numpy as np
    import torch
    from replay import attend, distribution, round_trip

    with np.load(HERE / (name + ".npz"), allow_pickle=False) as sample:
        q, k, v, rel, sink = [np.ascontiguousarray(sample[a], dtype="f4") for a in ("q", "k", "v", "rel", "sink")]
        table = np.ascontiguousarray(sample["table"] if name == "global" else np.load(HERE / "table.npy"), dtype="f4")
    count, kv_heads, dim = k.shape
    heads = len(q)
    group_count = kv_heads * dim // 32
    ptr, integer, long = C.c_void_p, C.c_int, C.c_int64
    pack = library.memra_ink2g_pack_kv_planes
    pack.argtypes = [ptr] * 4 + [long, long, ptr, integer, integer, integer, integer, ptr]
    forward = library.memra_ink2g_attn_kv_planes_scheduled
    forward.argtypes = [ptr] * 6 + [long, ptr, long] + [integer] * 3 + [ptr] + [integer] * 5 + [ptr, C.c_size_t] + [integer] * 7 + [ptr]
    query, key, value, relative, bias_table, sinks = [torch.from_numpy(a).cuda() for a in (q, k, v, rel, table, sink)]
    output = torch.empty_like(query)
    scratch = torch.empty((heads, count), dtype=torch.float64, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    ring = count if name == "window" else 0
    offset = 7 if ring else 0
    bias = rel.astype("f8") @ table[:, count - 1::-1].astype("f8")

    def physical(source, bits):
        groups = source.reshape(-1, 32)
        limit = (1 << (bits - 1)) - 1
        scale = (np.max(np.abs(groups), axis=1, keepdims=True) / np.float32(limit)).astype("<f2")
        divisor = np.where(scale != 0, scale.astype("f4"), np.float32(1))
        codes = np.clip(np.rint(groups / divisor), -limit, limit).astype("i1")
        if bits == 8:
            payload = codes.view("u1")
        else:
            unsigned = (codes + limit).astype("u1")
            payload = (unsigned[:, ::2] & 15) | ((unsigned[:, 1::2] & 15) << 4)
            if bits == 5:
                payload = np.column_stack((payload, np.packbits(unsigned >> 4, axis=1, bitorder="little")))
        packed = np.column_stack((scale.view("u1"), payload)).reshape(count, group_count, -1)
        return np.roll(packed, offset, axis=0)

    results = {}
    for kb, vb in ((8, 8), (5, 4), (4, 5)):
        device_k, device_v = [torch.empty((count, group_count, 2 + 4 * bits), device="cuda", dtype=torch.uint8)
                               for bits in (kb, vb)]
        rc = pack(key.data_ptr(), value.data_ptr(), device_k.data_ptr(), device_v.data_ptr(), ring, offset,
                  None, count, kv_heads * dim, kb, vb, stream)
        if rc:
            raise RuntimeError(f"pack returned {rc} for K{kb}/V{vb}")
        for packed, host, bits in ((device_k, k, kb), (device_v, v, vb)):
            np.testing.assert_array_equal(packed.cpu().numpy(), physical(host, bits))
        weights = distribution(q.astype("f8"), round_trip(k, kb).astype("f8"), bias, sink)
        expected = attend(weights, round_trip(v, vb).astype("f8"))
        args = (query.data_ptr(), relative.data_ptr(), bias_table.data_ptr(), sinks.data_ptr(),
                device_k.data_ptr(), device_v.data_ptr(), count, None, offset + count - 1, ring,
                table.shape[1], 0, output.data_ptr(), 1, heads, kv_heads, dim, rel.shape[1],
                scratch.data_ptr(), scratch.numel(), kb, vb, 0, 0, 0, 0, 0, stream)
        if forward(*args):
            raise RuntimeError("packed attention launch failed")
        observed = output.cpu().numpy().astype("f8")
        relative_l2 = float(np.linalg.norm(observed - expected) / np.linalg.norm(expected))
        assert np.isfinite(relative_l2) and relative_l2 < 1e-4, (name, kb, vb, relative_l2)
        trials = []
        for _ in range(7):
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            for _ in range(20):
                if forward(*args):
                    raise RuntimeError("timed attention launch failed")
            end.record()
            end.synchronize()
            trials.append(begin.elapsed_time(end) * 1000 / 20)
        results[f"K{kb}/V{vb}"] = dict(relative_l2_vs_cpu=relative_l2, packed_bytes_exact=True,
                                        warm_stream_us=trials, median_us=statistics.median(trials))
    return dict(rows=count, ring_offset=offset, arms=results)


def main(identity):
    manifest = HERE / "files.json"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == identity
    for name, expected in json.loads(manifest.read_bytes()).items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected
    assert hashlib.sha256((HERE / "libkv.so").read_bytes()).hexdigest() == "47a3795075e721eeb6da5cd07baf5c1860c32659dd8339531e46e4d2591b247b"
    import torch

    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True).strip()
    assert "RTX PRO 6000" in gpu and torch.cuda.device_count() == 1
    lib = C.CDLL(str(HERE / "libkv.so"))
    result = dict(package_sha256=identity, native_commit="a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e",
                  gpu=gpu, scope="Isolated warm-stream attention, including dispatch gaps", cases={})
    for case in ("global", "window"):
        result["cases"][case] = check_capture(case, lib)
    write("operator-report", dict(result, phase="complete"))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    try:
        main(sys.argv[1])
    except Exception:
        write("operator-error", dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
        raise
