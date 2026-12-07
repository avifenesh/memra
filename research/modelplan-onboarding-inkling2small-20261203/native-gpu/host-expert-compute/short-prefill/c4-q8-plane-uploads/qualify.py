"""Recheck field ordering, native code and parser before submitting the compiled operator."""
import json
from pathlib import Path
import subprocess
import sys
from hashlib import sha256

from run import ARMS, ORDERS, digest, summarize


HERE = Path(__file__).resolve().parent


def qualify(executable, log, nvcc):
    fixture=json.loads((HERE/"operator-fixtures.json").read_bytes())
    files=("operator.cu","exl3_mcg.cu","native_swiglu.cuh","run.py","operator-fixtures.json")
    assert digest(HERE/"exl3_mcg.cu")=="7514b7e753912f37dd5191bc17bdbf243d30ce6e551d85b00af6c7a6698bb712"
    assert digest(HERE/"native_swiglu.cuh")==fixture["activation_sha256"]
    for filename,bank in fixture["banks"].items():
        blob=(HERE/filename).read_bytes()
        assert sha256(blob).hexdigest()==bank["sha256"] and len(blob)==bank["bytes"]
        offset=0
        for i,field in enumerate(bank["fields"]):
            eid=bank["expert_ids"][i//9]
            role=("w1","w3","w2")[i//3%3]
            name=("trellis","suh","svh")[i%3]
            assert field["key"].endswith(f".experts.{eid}.{role}.{name}") and field["start"]==offset
            end=offset+field["bytes"]
            assert sha256(blob[offset:end]).hexdigest()==field["sha256"]
            offset=end
        assert offset==len(blob) and len(bank["fields"])==36
    lines=[]
    for i in range(1,17):
        for a in ORDERS[i%4]:
            values=(1,2,1,3,3,4) if a==3 else (1,2,2,4,4,5)
            lines.append("\t".join(map(str,(i,a,*values))))
    parsed=summarize("\n".join(lines))["summary"]
    assert parsed["all"]["median_overlap_ms"]==1 and all(parsed["held_back"]["paired_gain_ms"][name]==1 for name in ARMS[:-1])
    for bad in (lines[:-1],[lines[0],*lines], [l.replace("1\t3\t3\t4","1\t3\t1\t4") for l in lines]):
        try:
            summarize("\n".join(bad))
        except (AssertionError,IndexError):
            continue
        raise AssertionError("parser accepted malformed timing")
    stderr=log.read_text()
    assert "sm_120" in stderr and "selected_product" in stderr and "ink2g_swiglu_kernel" in stderr
    invocation=subprocess.run([executable],capture_output=True)
    assert invocation.returncode==1 and b"expected expert bank" in invocation.stderr
    return dict(checkpoint=fixture["checkpoint"],sources_sha256={f:digest(HERE/f) for f in files},
                binary_sha256=digest(executable),compile_log_sha256=digest(log),compiler=nvcc,
                fixtures_checked=72,parser_negative_controls=3,offline_build=True)


if __name__=="__main__":
    print(json.dumps(qualify(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),indent=2))
