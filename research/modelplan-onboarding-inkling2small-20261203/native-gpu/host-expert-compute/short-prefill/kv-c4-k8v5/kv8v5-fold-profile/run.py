"""Separate score, ordered value fold and launch gap in the measured RTX KV operator."""

import ctypes
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PARENT = "05933ddac8f20045006f1f0750eeeb81f18ed5aa19ab25bc781ab130f354fe30"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_kernels(events):
    calls = sorted((e for e in events if e.get("cat") == "kernel" and
                    any(s in e["name"] for s in ("attn_scores_kernel", "attn_fold_kernel"))),
                   key=lambda e: e["ts"])
    per_arm = 1 + 7 * 20
    assert len(calls) == 4 * per_arm, len(calls)
    result = {}
    for index, value_bits in enumerate((8, 5)):
        arm = calls[index * 2 * per_arm:(index + 1) * 2 * per_arm]
        rows = []
        for score, fold in zip(arm[::2], arm[1::2], strict=True):
            assert "attn_scores_kernel" in score["name"] and "Ink2gQ8Group" in score["name"]
            assert "attn_fold_kernel" in fold["name"] and f"Ink2gQ{value_bits}Group" in fold["name"]
            assert score["args"]["stream"] == fold["args"]["stream"]
            gap = fold["ts"] - (score["ts"] + score["dur"])
            assert gap >= -0.002 and min(score["dur"], fold["dur"]) > 0
            rows.append([score["dur"], fold["dur"], max(0.0, gap)])
        blocks = []
        for start in range(1, per_arm, 20):
            block = rows[start:start + 20]
            blocks.append([sum(row[j] for row in block) / len(block) for j in range(3)])
        result[f"K8/V{value_bits}"] = {"calls_per_kernel": per_arm, "blocks_us": blocks,
                                      "median_score_us": median(b[0] for b in blocks),
                                      "median_fold_us": median(b[1] for b in blocks),
                                      "median_score_to_fold_gap_us": median(b[2] for b in blocks)}
    return result


def save(name, result):
    out = ROOT / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / (name + ".json")
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(identity):
    assert digest(HERE / "files.json") == identity
    for name, expected in json.loads((HERE / "files.json").read_bytes()).items():
        assert digest(HERE / name) == expected
    parent = ROOT / "engine" / ("memra-mel-kv8v5-operator-" + PARENT[:16])
    assert digest(parent / "files.json") == PARENT
    for name, expected in json.loads((parent / "files.json").read_bytes()).items():
        assert digest(parent / name) == expected
    sys.path.insert(0, str(parent))
    spec = importlib.util.spec_from_file_location("measured_kv", parent / "run.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    import torch

    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True).strip()
    original = json.loads((HERE / "operator-report.json").read_bytes())
    assert original["package_sha256"] == PARENT and original["gpu"] == gpu and torch.cuda.device_count() == 1
    library = ctypes.CDLL(str(parent / "libkv.so"))
    result = {"package_sha256": identity, "parent_package_sha256": PARENT, "gpu": gpu, "cases": {}, "phase": "profiling"}
    for name in ("global", "window"):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profiler:
            capture = native.check_capture(name, library)
        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp) / "trace.json"
            profiler.export_chrome_trace(str(trace))
            kernels = compare_kernels(json.loads(trace.read_bytes())["traceEvents"])
        assert capture["rows"] == original["cases"][name]["rows"]
        for key, arm in capture["arms"].items():
            assert arm["packed_bytes_exact"] and arm["relative_l2_vs_cpu"] == original["cases"][name]["arms"][key]["relative_l2_vs_cpu"]
        result["cases"][name] = {"rows": capture["rows"], "ring_offset": capture["ring_offset"], "kernels": kernels}
        save("operator-report", result)
    save("operator-report", dict(result, phase="complete"))


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception:
        save("operator-error", {"package_sha256": sys.argv[1], "error": traceback.format_exc()})
        raise
