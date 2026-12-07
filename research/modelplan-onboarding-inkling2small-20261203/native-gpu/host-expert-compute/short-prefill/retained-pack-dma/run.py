"""Test page-locking and event-fenced expert slot reuse on the sponsored GPU."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
PARENT = "f3d752310c9d8f5429a61df053254e120d1d8ce17f4785172cead80ce46a3ae7"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(out, name, data):
    tmp = out / (name + ".pending")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(out / (name + ".json"))


def sample_memory():
    pairs = (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return {k: int(v.split()[0]) * 1024 for k, v in pairs if k in ("MemTotal", "MemAvailable", "Mlocked", "Unevictable")}


def main(identity, out):
    assert sha(HERE / "files.json") == identity
    for name, digest in json.loads((HERE / "files.json").read_bytes()).items():
        assert sha(HERE / name) == digest
    parent = HERE.parent / ("memra-mel-c4-q8-plane-uploads-" + PARENT[:16])
    assert sha(parent / "files.json") == PARENT
    index = json.loads((parent / "files.json").read_bytes())
    assert sha(parent / "operator-fixtures.json") == index["operator-fixtures.json"]
    meta = json.loads((parent / "operator-fixtures.json").read_bytes())
    banks = [parent / name for name in ("layer0.bin", "layer40.bin")]
    for path in banks:
        bank = meta["banks"][path.name]
        assert sha(path) == bank["sha256"] == index[path.name]
        assert path.stat().st_size == bank["bytes"] and len(bank["expert_ids"]) == 4
    query = ["nvidia-smi", "--query-gpu=name,uuid,memory.total,memory.used", "--format=csv,noheader,nounits"]
    gpu = subprocess.check_output(query, text=True).strip()
    assert gpu.split(",")[0] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    proof = json.loads((HERE / "cpu-selection.json").read_bytes())
    assert proof["checkpoint"] == meta["checkpoint"]
    with tempfile.TemporaryDirectory(dir=out) as name:
        binary = Path(name) / "probe"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "probe.cpp",
                        "-I/usr/local/cuda/include", "-L/usr/local/cuda/lib64", "-Wl,-rpath,/usr/local/cuda/lib64",
                        "-lcudart", "-o", binary], check=True, timeout=90)
        data = dict(phase="measuring", package_sha256=identity, checkpoint=meta["checkpoint"], gpu=gpu,
                    binary_sha256=sha(binary), parent_package_sha256=PARENT, memory_before=sample_memory(), cases={})
        save(out, "dma-report", data)
        for label, counts in (("small", [3, 3]), ("eight_gib", [568, 111])):
            p = subprocess.run([binary, *banks, *map(str, counts), "0"], text=True, capture_output=True, timeout=180)
            if p.returncode:
                raise RuntimeError(p.stderr[-750:])
            result = json.loads(p.stdout)
            if result["allocated"]:
                assert result["bytes"] == 11988992 * counts[0] + 15970304 * counts[1]
                assert result["verified_complete_outputs"] == 12 and len(result["eviction_wait_ms"]) == 2
            else:
                assert result["cuda_error"] and result["failed_class"] in (0, 1)
            data["cases"][label] = result
            save(out, "dma-report", data)
        data.update(phase="complete", memory_after=sample_memory(),
                    full_arena_verified=data["cases"]["eight_gib"]["allocated"] and data["cases"]["eight_gib"]["pending_before_eviction"] == 2,
                    scope="Standalone sponsored CUDA test with physical checkpoint banks. Model weights and reserved KV are absent. "
                          "Pending events are observed before slot eviction. A serving run must qualify co-resident host capacity, transfer scheduling and model quality.")
        save(out, "dma-report", data)


if __name__ == "__main__":
    output = HERE.parent.parent / "results" / HERE.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        main(sys.argv[1], output)
    except Exception:
        save(output, "dma-error", dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
        raise
