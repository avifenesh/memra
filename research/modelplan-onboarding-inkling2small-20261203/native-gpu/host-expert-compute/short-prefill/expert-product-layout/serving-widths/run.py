"""Time the decoder alternatives on native historical waves matching six hot serving shapes."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

from layout_timings import ARMS, parse, save, sha
from materialize import materialize

HERE = Path(__file__).resolve().parent
NAMES = dict(
    zip(ARMS, ("native", "fixed_scalar", "packed_half", "lookup"), strict=True)
)


def timings(raw, width):
    parsed = parse(raw, width)
    for case in parsed.values():
        for cycle, row in case["raw_us"].items():
            case["raw_us"][cycle] = {NAMES[k]: v for k, v in row.items()}
        for half, group in case["halves"].items():
            case["halves"][half] = {NAMES[k]: v for k, v in group.items()}
    return parsed


def measure(package, out):
    assert sha(HERE / "files.json") == package and all(
        sha(HERE / f) == v
        for f, v in json.loads((HERE / "files.json").read_bytes()).items()
    )
    query = [
        "nvidia-smi",
        "--query-gpu=name,uuid,pstate,clocks.current.graphics,clocks.current.memory",
        "--format=csv,noheader,nounits",
    ]
    gpu = subprocess.check_output(query, text=True).strip()
    assert gpu.startswith("NVIDIA RTX PRO 6000 Blackwell Server Edition,")
    plan = HERE / "pilot-plan.json"
    cpu = json.loads((HERE / "pilot-cpu.json").read_bytes())
    assert cpu["plan_sha256"] == sha(plan)
    dest = out / "mul1-products.json"
    result = dict(
        phase="preparation",
        package_sha256=package,
        gpu_before=gpu,
        checkpoint=cpu["checkpoint"],
        plan_sha256=sha(plan),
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
        assert materialize(plan, work) == cpu
        binary = work / "probe"
        compiler = out / "compiler.log"
        with compiler.open("w") as log:
            subprocess.run(
                [
                    "/usr/local/cuda/bin/nvcc",
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_120",
                    "-Xptxas=-v",
                    HERE / "probe.cu",
                    "-o",
                    binary,
                ],
                check=True,
                timeout=180,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        result.update(
            native_sha256=sha(binary),
            compiler_log_sha256=sha(compiler),
            phase="profiling",
        )
        save(dest, result)
        for name, case in cpu["cases"].items():
            if name in result["cases"]:
                continue
            assert case["bits"] == 3 and 0 < case["width"] <= 32
            bank = work / (name + ".bin")
            route = work / (name + ".route")
            assert (
                sha(bank) == case["bank_sha256"] and sha(route) == case["route_sha256"]
            )
            raw = subprocess.check_output(
                [binary, bank, route, HERE / "mul1-fp16.bin"], text=True, timeout=180
            )
            result["cases"][name] = dict(
                width=case["width"],
                unique_experts=case["experts"],
                bits=case["bits"],
                exhaustive_codeword_checks=65536,
                correct_measured_outputs=len(raw.splitlines()),
                timings=timings(raw, case["width"]),
            )
            save(dest, result)
        assert (
            set(result["cases"]) == set(cpu["cases"])
            and sum(r["correct_measured_outputs"] for r in result["cases"].values())
            == 2304
        )
    result.update(
        phase="complete",
        gpu_after=subprocess.check_output(query, text=True).strip(),
        scope="Six three-bit layers and native historical route partitions chosen by time in a measured four-user serving trace. Activations are deterministic. Every measured matrix product is checked bitwise. Kernel observations require a matched HTTP trial for promotion.",
    )
    save(dest, result)


if __name__ == "__main__":
    out = HERE.parent.parent / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    try:
        measure(sys.argv[1], out)
    except Exception:
        save(
            out / "mul1-error.json",
            dict(package_sha256=sys.argv[1], error=traceback.format_exc()),
        )
        raise
