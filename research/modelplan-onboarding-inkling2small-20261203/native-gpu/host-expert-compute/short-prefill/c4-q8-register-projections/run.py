"""Run independently checked four-row packed projections on real checkpoint matrices."""

import ctypes
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PARENT = "2cb3054ada7bc70d6fe7e53e76708569702bd129dfa576803faa7afe6c7fc58f"
ARMS = ("stock", "stock_paired_decoder", "register_8warps_1column", "register_8warps_2columns",
        "register_4warps_1column", "register_4warps_2columns")
GPU = "GPU-cd2a0fff-afa1-46fa-e79a-3051683784d1"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bind(package):
    assert digest(HERE / "files.json") == package
    for name, expected in read(HERE / "files.json").items():
        assert digest(HERE / name) == expected, name
    parent = HERE.parent / f"memra-mel-c1-q8-gemv-{PARENT[:16]}"
    assert digest(parent / "files.json") == PARENT
    assert digest(parent / "run.py") == read(parent / "files.json")["run.py"]
    spec = importlib.util.spec_from_file_location("projection_fixtures", parent / "run.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    fixture = read(HERE / "fixtures.json")
    original = read(parent / "fixtures.json")
    assert all(fixture[key] == original[key] for key in ("checkpoint", "inputs", "encoder"))
    assert set(fixture["weights"]) == {"query", "gate", "output", "router"}
    assert all(value == original["weights"][key] for key, value in fixture["weights"].items())
    gold = read(HERE / "cpu-proof.json")
    assert gold["fixtures_sha256"] == digest(HERE / "fixtures.json")
    assert gold["reference_sha256"] == read(parent / "cpu-proof.json")["reference_sha256"]
    build = read(HERE / "build.json")
    binary = Path(build["directory"]) / "operator.so"
    assert digest(binary) == build["binary_sha256"]
    fn = ctypes.CDLL(str(binary)).measure_four
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t,
                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                   ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return helper, fixture, gold, build, fn


def load_inputs(helper, fixture, folder):
    entries = [fixture["encoder"], fixture["inputs"], *(v["source"] for v in fixture["weights"].values() if "source" in v)]
    for item in entries:
        parent = HERE.parent / item["directory"]
        assert digest(parent / "files.json") == item["package_sha256"]
        assert read(parent / "files.json")[item["filename"]] == item["sha256"]
        (folder / item["filename"]).symlink_to(parent / item["filename"])
    gate = HERE / "gate.bf16"
    assert digest(gate) == fixture["weights"]["gate"]["receipt"]["source_sha256"]
    (folder / "gate.bf16").symlink_to(gate)
    return helper.local_inputs(fixture, folder, folder)


def save(out, name, data):
    pending = out / (name + ".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(out / (name + ".json"))


def gpu_state():
    info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,pstate,clocks.current.sm,clocks.current.memory,power.draw",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    assert info.split(",")[:2] == ["NVIDIA RTX PRO 6000 Blackwell Server Edition", " " + GPU]
    return info


def main(package, out):
    helper, fixture, gold, build, fn = bind(package)
    rounds = 4 * len(ARMS)
    report = dict(package_sha256=package, checkpoint=fixture["checkpoint"], arms=ARMS, phase="encoding",
                  gpu_before=gpu_state(), build_sha256=digest(HERE / "build.json"), binary_sha256=build["binary_sha256"],
                  cpu_proof_sha256=digest(HERE / "cpu-proof.json"), suites={})
    save(out, "four-row", report)
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        vectors, arrays = load_inputs(helper, fixture, Path(temporary))
        for role, names in fixture["suites"].items():
            assert names == [role]
            reference = gold["suites"][role]
            n, k = fixture["weights"][role]["receipt"]["shape"]
            x = helper.suite_inputs(names, k, vectors)
            assert helper.sha_array(x) == reference["inputs_sha256"]
            _, packed, blocks = arrays[role]
            report["suites"][role] = {}
            for cold in (True, False):
                phase = "cold" if cold else "warm"
                report.update(phase="profiling", active_role=role, cache_condition=phase)
                save(out, "four-row", report)
                output = np.full((8, n), np.nan, "<f4")
                times = np.full((rounds, len(ARMS)), np.nan, "<f4")
                code = fn(n, k, packed.nbytes, blocks.nbytes, packed.ctypes.data, blocks.ctypes.data,
                          x.ctypes.data, rounds, int(cold), times.ctypes.data, output.ctypes.data)
                assert code == 0 and np.isfinite(output).all(), (role, phase, code)
                assert np.isfinite(times).all() and (times > 0).all()
                identity = helper.sha_array(output)
                assert identity == reference["output_sha256"] and output.size == reference["outputs"]
                report["suites"][role][phase] = dict(checked_outputs=int(output.size), output_sha256=identity,
                                                      raw_ms=times.tolist(), median_ms=[median(v.tolist()) for v in times.T],
                                                      exact=True, concurrent_rows=4, distinct_batches=2)
    report.update(phase="complete", gpu_after=gpu_state())
    save(out, "four-row", report)


if __name__ == "__main__":
    output = ROOT / "results" / HERE.name
    output.mkdir(exist_ok=True, parents=True)
    try:
        main(sys.argv[1], output)
    except Exception:
        save(output, "four-row-error", dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
        raise
