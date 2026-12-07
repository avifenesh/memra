"""Record static SM120 instruction mixes and validate CLI inputs with the GPU hidden."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def run():
    compiler = (HERE / "compiler.log").read_text()
    sass = (HERE / "native.sass").read_text()
    mixes = {}
    for key, token in [
        ("fixed_scalar", "_Z12fixed_scalar"),
        ("packed_half", "_Z14decode_productIL12WeightDecode0"),
        ("lookup", "_Z14decode_productIL12WeightDecode1"),
    ]:
        full = re.search(rf"Compiling entry function '({token}[^']*)'", compiler).group(
            1
        )
        section = compiler.split(f"Compiling entry function '{full}'", 1)[1].split(
            "Compiling entry function", 1
        )[0]
        assert (
            "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in section
        )
        registers = int(re.search(r"Used (\d+) registers", section)[1])
        block = sass.split(f"Function : {full}\n", 1)[1].split("Function :", 1)[0]
        ops = Counter(
            re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9]*)[.\s]", block)
        )
        assert ops and ops["FFMA"] > 0 and ops["LDG"] > 0
        mixes[key] = dict(
            registers=registers,
            static_instructions=sum(ops.values()),
            opcodes=dict(sorted(ops.items())),
            mul1_weight_affine_fma=sum(
                "HFMA2 " in l and "-10.3828125, -10.3828125" in l
                for l in block.splitlines()
            ),
            table_half_loads=block.count("LDG.E.U16"),
            stack_bytes=0,
            spill_bytes=0,
        )
    assert [
        mixes[k]["mul1_weight_affine_fma"]
        for k in ("fixed_scalar", "packed_half", "lookup")
    ] == [8, 4, 0]
    assert mixes["lookup"]["table_half_loads"] == 8
    work_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    invalid = {}
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        table = p / "t"
        table.touch()
        bank = p / "b"
        bank.touch()
        route = p / "r"
        for name, content, error in [
            ("gap", "0 2", "missing expert"),
            ("too_wide", "0 " * 33, "invalid descriptor"),
            ("bad", "0 no", "incomplete descriptor"),
            ("length", "0", "file length mismatch"),
        ]:
            route.write_text(content)
            result = subprocess.run(
                [HERE / "probe", bank, route, table],
                env=work_env,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 1 and result.stderr.strip() == error
            invalid[name] = error
    return dict(
        gpu_hidden=True,
        target="sm_120",
        source_sha256={
            f: sha(HERE / f)
            for f in (
                "probe.cu",
                "mul1.cuh",
                "layout_native.cu",
                "packed_tile_index.cuh",
            )
        },
        native_sha256=sha(HERE / "probe"),
        compiler_log_sha256=sha(HERE / "compiler.log"),
        sass_sha256=sha(HERE / "native.sass"),
        kernels=mixes,
        rejected=invalid,
    )


if __name__ == "__main__":
    proof = run()
    (HERE / "native-check.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(
        {
            k: (v["registers"], v["static_instructions"], v["opcodes"].get("HFMA2", 0))
            for k, v in proof["kernels"].items()
        }
    )
