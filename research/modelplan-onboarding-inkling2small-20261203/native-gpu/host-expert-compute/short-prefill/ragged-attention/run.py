"""Profile independent Q8 cache histories at the actual Layby decode positions."""

import ctypes as C
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = Path("/data/workspace/inkling-small/results") / HERE.name
HEADS = 48


class Slot(C.Structure):
    _fields_ = [("keys", C.c_void_p), ("values", C.c_void_p), ("capacity", C.c_int64),
                ("position", C.c_int64), ("score_offset", C.c_int64),
                ("window", C.c_int), ("live", C.c_int)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    p = OUT / (name + ".pending")
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    p.replace(OUT / (name + ".json"))


def exact(a, b, when):
    dtype = torch.int64 if a.dtype == torch.float64 else torch.int32
    aa, bb = a.view(dtype).flatten(), b.view(dtype).flatten()
    if not torch.equal(aa, bb):
        j = int(torch.nonzero(aa != bb)[0].item())
        raise ValueError(f"{when} mismatch at {j}, expected {aa[j].item()}, got {bb[j].item()}")


def measure(case, dims, masked, op, source, eviction):
    rows = len(dims)
    keys, query, relative, table, expected = source
    # Independent, reproducible histories derived from captured activations. Different
    # permutations and value buffers make a session pointer or ring-index mixup visible.
    owners, q, rel, descriptors = [], [], [], []
    words = 0
    for i, (pos, cap, window) in enumerate(dims):
        live = min(pos + 1, window) if window else pos + 1
        physical = min(cap, pos + 1)
        index = (torch.arange(physical, device="cuda") + i * 77) % len(keys)
        k = keys[index].contiguous()
        v = keys[(index * 3 + i + 13) % len(keys)].contiguous()
        owners.extend((k, v))
        descriptors.append(Slot(k.data_ptr(), v.data_ptr(), cap, pos, words, window, live))
        q.append(query.roll(i, 0))
        rel.append(relative.roll(i * 2, 0))
        words += HEADS * live
    slots = (Slot * rows)(*descriptors)
    q, rel = torch.stack(q), torch.stack(rel)
    sink = torch.randn((rows, HEADS), device="cuda")
    gpu_stream = torch.cuda.current_stream().cuda_stream
    sent = -123456.5
    outputs = [torch.full((q.numel() + 2,), sent, device="cuda") for _ in range(2)]
    scores = [torch.full((words + 2,), sent, dtype=torch.float64, device="cuda") for _ in range(2)]

    def launch(arm, fold=True, separate=False):
        rc = op(arm, int(fold), int(separate), rows, slots, q.data_ptr(), rel.data_ptr(), table.data_ptr(),
                sink.data_ptr(), masked, scores[arm][1:].data_ptr(), words,
                outputs[arm][1:].data_ptr(), gpu_stream)
        if rc:
            raise ValueError(f"{case} arm {arm} CUDA return {rc}")

    for arm in (0, 1):
        launch(arm, fold=False, separate=True)
    exact(scores[0], scores[1], case + " raw scores")
    if case == "captured-and-wrapped":
        exact(expected.flatten(), scores[1][1:1 + expected.numel()], "independent CPU captured scores")
    for s in descriptors:
        buf = scores[1].narrow(0, 1 + s.score_offset, HEADS * s.live).reshape(HEADS, s.live)
        valid = min(s.live, 1024) if masked else s.live
        assert torch.isfinite(buf[:, :valid]).all().item()
        assert (buf[:, :valid] != sent).all().item()
        assert torch.isneginf(buf[:, valid:]).all().item()
    for arm in (0, 1):
        launch(arm)
    exact(outputs[0], outputs[1], case + " folded output")
    assert torch.isfinite(outputs[1]).all().item() and (outputs[1][1:-1] != sent).all().item()
    for data in [*scores, *outputs]:
        assert data[0].item() == data[-1].item() == sent
    timings = {}
    for regime in ("warm", "evicted"):
        samples = []
        for i in range(12):
            elapsed = [None, None]
            for arm in ((0, 1) if i % 2 == 0 else (1, 0)):
                if regime == "evicted":
                    eviction.zero_()
                else:
                    launch(arm)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                launch(arm)
                end.record()
                end.synchronize()
                elapsed[arm] = start.elapsed_time(end)
            samples.append(elapsed)
        timings[regime] = {"milliseconds": samples,
                           "paired_speedup": statistics.median(a / b for a, b in samples)}
    trace = {}
    for arm in (0, 1):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as profile:
            launch(arm)
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "trace.json"
            profile.export_chrome_trace(str(p))
            events = [e for e in json.loads(p.read_bytes())["traceEvents"] if e.get("cat") == "kernel"
                      and ("ink2g_attn_" in e["name"] or "ragged_q8_" in e["name"])]
            assert len(events) == (2 if arm else 2 * rows), (case, arm, len(events))
            trace[arm] = [{"name": e["name"], "us": e["dur"], "grid": e["args"]["grid"]} for e in events]
    return {"case": case, "positions_capacities_windows": dims, "masked": masked, "score_words": words,
            "output_words": q.numel(), "independent_cpu_scores": expected.numel() if case == "captured-and-wrapped" else 0,
            "output_sha256": hashlib.sha256(outputs[1][1:-1].cpu().numpy().tobytes()).hexdigest(),
            "timings": timings, "cupti": trace}


def run(digest):
    files = json.loads((HERE / "files.json").read_bytes())
    assert sha(HERE / "files.json") == digest and all(sha(HERE / k) == v for k, v in files.items())
    assert torch.cuda.device_count() == 1 and "RTX PRO 6000" in torch.cuda.get_device_name(0)
    torch.manual_seed(601)
    op = C.CDLL(str(HERE / "attention.so")).memra_trial_ragged_q8
    p, i = C.c_void_p, C.c_int
    op.argtypes = [i, i, i, i, C.POINTER(Slot), p, p, p, p, i, p, C.c_size_t, p, p]
    op.restype = i
    with np.load(HERE / "captured.npz") as f:
        source = [torch.from_numpy(f[k]).cuda() for k in ("k", "q", "rel", "table", "expected")]
    geometry = json.loads((HERE / "geometry.json").read_bytes())
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    evict = torch.empty(256 * 1024**2, device="cuda", dtype=torch.uint8)
    report = {"package_sha256": digest, "gpu": gpu, "source": geometry, "cases": []}
    cases = [("captured-and-wrapped", [(1023, 1024, 0), (1370, 1151, 1024)], False)]
    panel = geometry["panel"]
    for n in (2, 8):
        members = sorted(panel, key=lambda m: m["prompt"])[:2] if n == 2 else panel
        for sliding in (False, True):
            dims = []
            for row in members:
                cap = min(row["capacity"], 1151) if sliding else row["capacity"]
                dims.append((row["prompt"], cap, min(cap, 1024) if sliding else 0))
            cases.append((f"c{n}-" + ("window" if sliding else "full"), dims, sliding))
    for name, dims, masked in cases:
        report["cases"].append(measure(name, dims, masked, op, source, evict))
        save("progress", report)
    save("report", report)


if __name__ == "__main__":
    digest, = sys.argv[1:]
    OUT.mkdir(exist_ok=True, parents=True)
    try:
        run(digest)
    except Exception:
        save("error", {"package_sha256": digest, "reason": traceback.format_exc()[-2600:]})
        raise
