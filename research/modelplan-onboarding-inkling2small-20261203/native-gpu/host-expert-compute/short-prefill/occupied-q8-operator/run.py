"""Profile the exact qualified score and fold kernels with independently populated Q8 histories."""

from pathlib import Path
from statistics import median
import ctypes as C
import hashlib
import json
import sys
import traceback

from protocol import cases, validation

HERE = Path(__file__).resolve().parent
OUT = Path("/data/workspace/inkling-small/results") / HERE.name


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    target = OUT / (name + ".json")
    tmp = target.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


def verify(digest):
    files = json.loads((HERE / "files.json").read_bytes())
    assert sha(HERE / "files.json") == digest and all(
        sha(HERE / k) == v for k, v in files.items()
    )
    proof = json.loads((HERE / "image-proof.json").read_bytes())
    assert proof["hashes"]["operator"] == files["attention.so"] and set(
        proof["roles"]
    ) == {"score", "fold", "joint_score", "joint_fold"}
    context = json.loads((HERE / "occupied-context.json").read_bytes())
    ready = json.loads((HERE / "operator-config.json").read_bytes())
    assert (
        ready["checkpoint"] == context["checkpoint"]
        and ready["qualified_binary_sha256"] == proof["hashes"]["qualified_native"]
    )
    assert (
        ready["capture_sha256"] == files["captured.npz"]
        and ready["measure_sha256"] == files["operator_fixture.py"]
    )
    assert context["score_workspace_bytes"] == ready["score_workspace_bytes"]
    checks = validation(context, ready["ring_bytes"])
    assert checks == ready["protocol"] or json.dumps(
        checks, sort_keys=True
    ) == json.dumps(ready["protocol"], sort_keys=True)
    return context, ready


def summarize(results, context):
    by_name = {r["case"]: r for r in results}
    summary = {}
    for users in (1, 4):
        for depth in (256, 131072, 262144):
            global_case = by_name[f"c{users}-{depth}-full"]
            ring = by_name[f"c{users}-{256 if depth == 256 else 262144}-window"]
            fits = global_case["score_words"] * 8 <= context["score_workspace_bytes"]
            full_arm = int(users > 1 and fits)
            window_arm = int(users > 1)
            values = {}
            for mode in ("warm", "evicted"):
                layer = lambda case, arm: median(
                    pair[arm] for pair in case["timings"][mode]["milliseconds"]
                )
                full = layer(global_case, full_arm)
                window = layer(ring, window_arm)
                total = 8 * full + 40 * window
                values[mode] = {
                    "current_full_layer_ms": full,
                    "current_window_layer_ms": window,
                    "estimated_attention_ms_per_step": total,
                    "attention_only_tok_s": users * 1000 / total,
                }
                if users == 4 and not fits:
                    values[mode]["estimated_attention_ms_with_larger_score_buffer"] = (
                        8 * layer(global_case, 1) + 40 * window
                    )
            summary[f"c{users}_{depth}"] = values
    return summary


def run(digest):
    import numpy as np
    import torch
    import operator_fixture as fixture

    context, ready = verify(digest)
    assert (
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name(0) == context["gpu"]
    )
    torch.manual_seed(601)
    op = C.CDLL(str(HERE / "attention.so")).memra_trial_ragged_q8
    p, i = C.c_void_p, C.c_int
    op.argtypes = [
        i,
        i,
        i,
        i,
        C.POINTER(fixture.Slot),
        p,
        p,
        p,
        p,
        i,
        p,
        C.c_size_t,
        p,
        p,
    ]
    op.restype = i
    with np.load(HERE / "captured.npz", allow_pickle=False) as z:
        source = [
            torch.from_numpy(z[k]).cuda()
            for k in ("k", "q", "rel", "table", "expected")
        ]
    eviction = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
    report = {
        "phase": "profiling",
        "checkpoint": context["checkpoint"],
        "gpu": context["gpu"],
        "package_sha256": digest,
        "cases": [],
        "scope": "CUDA event and CUPTI operator measurements on synthetic independent histories built from captured Q8 words. Confirmed individual scalar and joint SASS and resources against the qualified executable. One-user serving uses the scalar kernel. At four users the current full layer falls back to scalar when the sum of score ranges exceeds the admitted workspace. The larger scratch arm covers only the operator. End-to-end decode and long-context quality remain separate measurements.",
    }
    save("occupied-attention", report)
    for name, dims, masked in cases(context, ready["ring_bytes"]):
        r = fixture.measure(name, dims, masked, op, source, eviction)
        assert (
            len(r["timings"]["warm"]["milliseconds"])
            == len(r["timings"]["evicted"]["milliseconds"])
            == 12
        )
        r["actual_joint_eligible"] = (
            len(dims) >= 2 and r["score_words"] * 8 <= context["score_workspace_bytes"]
        )
        report["cases"].append(r)
        save("occupied-attention", report)
    assert report["cases"][0]["independent_cpu_scores"] == 49152
    report["summary"] = summarize(report["cases"], context)
    report["phase"] = "complete"
    save("occupied-attention", report)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--preflight":
        ctx, config = verify(sys.argv[2])
        print(json.dumps(validation(ctx, config["ring_bytes"])))
        sys.exit(0)
    (digest,) = sys.argv[1:]
    OUT.mkdir(exist_ok=True, parents=True)
    try:
        run(digest)
    except Exception:
        save(
            "occupied-attention-error",
            {"package_sha256": digest, "error": traceback.format_exc()},
        )
        raise
