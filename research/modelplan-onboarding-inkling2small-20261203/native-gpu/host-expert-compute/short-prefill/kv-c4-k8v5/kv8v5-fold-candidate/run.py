"""Measure a Q5 value-fold address change on the two frozen Inkling captures."""

import ctypes
import hashlib
import importlib.util
import json
import subprocess
import sys
import traceback
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PARENT = "05933ddac8f20045006f1f0750eeeb81f18ed5aa19ab25bc781ab130f354fe30"
FORMATS = ("K8/V8", "K8/V5")


def verify(directory, identity):
    manifest = directory / "files.json"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == identity
    for filename, digest in json.loads(manifest.read_bytes()).items():
        assert hashlib.sha256((directory / filename).read_bytes()).hexdigest() == digest


def save(name, value):
    out = ROOT / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / (name + ".json")
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class CaptureForward:
    """Copy the first output of each KV format for the untimed equivalence pass."""

    def __init__(self, library):
        self.launch = library.memra_ink2g_attn_kv_planes_scheduled
        self.sync = library.cudaStreamSynchronize
        self.sync.argtypes = [ctypes.c_void_p]
        self.copy = library.cudaMemcpy
        self.copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.outputs = {}

    @property
    def argtypes(self):
        return self.launch.argtypes

    @argtypes.setter
    def argtypes(self, types):
        self.launch.argtypes = types

    def __call__(self, *args):
        status = self.launch(*args)
        format_name = f"K{args[20]}/V{args[21]}"
        if status == 0 and format_name not in self.outputs:
            size = args[13] * args[14] * args[16] * ctypes.sizeof(ctypes.c_float)
            output = ctypes.create_string_buffer(size)
            assert self.sync(args[-1]) == 0 and self.copy(output, args[12], size, 2) == 0
            self.outputs[format_name] = hashlib.sha256(output.raw).hexdigest()
        return status


class OutputCapture:
    def __init__(self, library):
        self.memra_ink2g_pack_kv_planes = library.memra_ink2g_pack_kv_planes
        self.memra_ink2g_attn_kv_planes_scheduled = CaptureForward(library)


def compare_case(name, native, libraries, original):
    outputs = {}
    for arm, library in libraries.items():
        checked = OutputCapture(library)
        case = native.check_capture(name, checked)
        assert case["rows"] == original["rows"] and case["ring_offset"] == original["ring_offset"]
        for fmt in FORMATS:
            assert case["arms"][fmt]["packed_bytes_exact"]
            assert case["arms"][fmt]["relative_l2_vs_cpu"] == original["arms"][fmt]["relative_l2_vs_cpu"]
        outputs[arm] = checked.memra_ink2g_attn_kv_planes_scheduled.outputs
    assert outputs["original"] == outputs["control"] == outputs["candidate"]
    assert set(outputs["control"]) == set(FORMATS)

    pairs = []
    for order in (("control", "candidate"), ("candidate", "control")) * 2:
        timings = {}
        for arm in order:
            capture = native.check_capture(name, libraries[arm])
            timings[arm] = {fmt: capture["arms"][fmt]["warm_stream_us"] for fmt in FORMATS}
        ratios = {fmt: median(timings["control"][fmt]) / median(timings["candidate"][fmt]) for fmt in FORMATS}
        pairs.append(dict(order=order, intervals_us=timings, control_over_candidate=ratios))
    return dict(rows=case["rows"], ring_offset=case["ring_offset"], output_sha256=outputs["control"],
                pairs=pairs, median_paired_speedup={fmt: median(p["control_over_candidate"][fmt] for p in pairs)
                                                    for fmt in FORMATS})


def main(identity):
    verify(HERE, identity)
    parent = ROOT / "engine" / ("memra-mel-kv8v5-operator-" + PARENT[:16])
    verify(parent, PARENT)
    original = json.loads((HERE / "operator-report.json").read_bytes())
    assert original["package_sha256"] == PARENT
    spec = importlib.util.spec_from_file_location("frozen_kv_capture", parent / "run.py")
    native = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(parent))
    spec.loader.exec_module(native)
    import torch

    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True).strip()
    assert original["gpu"] == gpu and "RTX PRO 6000" in gpu and torch.cuda.device_count() == 1
    paths = dict(original=parent / "libkv.so", control=HERE / "control.so", candidate=HERE / "candidate.so")
    libraries = {k: ctypes.CDLL(str(path)) for k, path in paths.items()}
    result = dict(package_sha256=identity, parent_package_sha256=PARENT, gpu=gpu, cases={}, phase="measuring")
    for name in ("global", "window"):
        result["cases"][name] = compare_case(name, native, libraries, original["cases"][name])
        save("operator-report", result)
    save("operator-report", dict(result, phase="complete"))


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception:
        save("operator-error", dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
        raise
