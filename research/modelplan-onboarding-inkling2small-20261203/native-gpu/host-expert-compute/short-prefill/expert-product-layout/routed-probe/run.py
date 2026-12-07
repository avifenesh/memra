"""Time 32 routed expert-token pairs on the sponsored RTX with authentic expert reuse."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import traceback

from materialize import materialize

HERE = Path(__file__).resolve().parent
ARMS = ("native", "fixed_native", "output_major", "output_group8")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def parse(raw, width):
    rows = {}
    for line in raw.splitlines():
        part, pairs, cold, cycle, arm, reps, time_ms = line.split("\t")
        part, pairs, cold, cycle, arm, reps = map(
            int, (part, pairs, cold, cycle, arm, reps)
        )
        assert (
            pairs == width
            and cold in (0, 1)
            and part in (0, 1, 2)
            and reps == (1 if cold else 24)
        )
        value = float(time_ms) * 1000 / reps
        assert 0 < value < 1e6
        key = ("gate", "up", "down")[part] + ("_cold" if cold else "_warm")
        data = rows.setdefault(key, {}).setdefault(cycle, {})
        assert ORDERS[cycle % 4][len(data)] == arm
        data[ARMS[arm]] = value
    assert len(rows) == 6
    result = {}
    for name, cycles in rows.items():
        assert set(cycles) == set(range(16)) and all(
            set(r) == set(ARMS) for r in cycles.values()
        )
        halves = {}
        for label, span in (("first", range(8)), ("held_back", range(8, 16))):
            halves[label] = {
                arm: dict(
                    median_us=median(cycles[c][arm] for c in span),
                    paired_speedup=median(
                        cycles[c]["native"] / cycles[c][arm] for c in span
                    ),
                )
                for arm in ARMS
            }
        result[name] = dict(raw_us=cycles, halves=halves)
    return result


def save(path, obj):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(obj, indent=2) + "\n")
    pending.replace(path)


def run(package, out):
    assert sha(HERE / "files.json") == package
    manifest = json.loads((HERE / "files.json").read_bytes())
    assert all(sha(HERE / name) == digest for name, digest in manifest.items())
    plan = HERE / "archive-plan.json"
    cpu = json.loads((HERE / "archived-cpu.json").read_bytes())
    assert cpu["plan_sha256"] == sha(plan)
    dest = out / "routed-products.json"
    query = [
        "nvidia-smi",
        "--query-gpu=name,uuid,pstate,clocks.current.memory,clocks.current.graphics",
        "--format=csv,noheader,nounits",
    ]
    gpu = subprocess.check_output(query, text=True).strip()
    assert gpu.split(",")[0] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    result = dict(
        phase="preparation",
        package_sha256=package,
        checkpoint=cpu["checkpoint"],
        plan_sha256=sha(plan),
        gpu_before=gpu,
        cases={},
    )
    if dest.exists():
        prior = json.loads(dest.read_bytes())
        assert prior["package_sha256"] == package and prior["plan_sha256"] == sha(plan)
        if prior["phase"] == "complete":
            return
        result["cases"] = prior["cases"]
    save(dest, result)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        restored = materialize(plan, work)
        assert restored == cpu
        compiler = "/usr/local/cuda/bin/nvcc"
        log = out / "compiler.log"
        with log.open("w") as target:
            subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_120",
                    "-Xptxas=-v",
                    str(HERE / "probe.cu"),
                    "-o",
                    str(work / "probe"),
                ],
                stdout=target,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=170,
            )
        result.update(
            native_sha256=sha(work / "probe"),
            compiler_log_sha256=sha(log),
            phase="profiling",
        )
        save(dest, result)
        for name, case in cpu["cases"].items():
            if name in result["cases"]:
                continue
            bank, route = work / (name + ".bin"), work / (name + ".route")
            assert (
                sha(bank) == case["bank_sha256"] and sha(route) == case["route_sha256"]
            )
            capture = work / "transform.bin"
            data = subprocess.check_output(
                [
                    str(work / "probe"),
                    str(bank),
                    str(case["bits"]),
                    str(capture),
                    str(route),
                ],
                text=True,
                timeout=160,
            )
            cases = parse(data, case["width"])
            with capture.open("rb") as stream:
                for matrix in case["transformed"]:
                    sample = stream.read(matrix["bytes"])
                    assert (
                        len(sample) == matrix["bytes"]
                        and sha256(sample).hexdigest() == matrix["sha256"]
                    )
                assert not stream.read(1)
            capture.unlink()
            result["cases"][name] = dict(
                width=case["width"],
                unique_experts=case["experts"],
                bits=case["bits"],
                checked_transforms=len(case["transformed"]),
                timings=cases,
            )
            save(dest, result)
    assert set(result["cases"]) == set(cpu["cases"]) and all(
        r["width"] == 32 for r in result["cases"].values()
    )
    result.update(
        phase="complete",
        gpu_after=subprocess.check_output(query, text=True).strip(),
        scope="Operator-only benchmark of full-width four-user route descriptors. Each case uses original checkpoint weights, real archived expert reuse, and deterministic activations. All timed candidate FP32 outputs are checked against the native kernel. Cold sweeps read three device L2 capacities, and warm sweeps prime each kernel. End-to-end service and current native route multiplicities require their own measurements.",
    )
    save(dest, result)


if __name__ == "__main__":
    target = HERE.parent.parent / "results" / HERE.name
    target.mkdir(parents=True, exist_ok=True)
    try:
        run(sys.argv[1], target)
    except Exception:
        save(
            target / "product-error.json",
            dict(package_sha256=sys.argv[1], error=traceback.format_exc()),
        )
        raise
