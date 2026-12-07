"""Measure the two-stage DMA schedule on the sponsored RTX under the existing GPU lock."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import traceback


HERE = Path(__file__).resolve().parent
RESULTS = Path("/data/workspace/inkling-small/results")
ARMS = ("native_bulk","ordered_bulk","ordered_serial","ordered_overlap")
ORDERS = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
FLAGS = ["-O3","-arch=sm_120","-std=c++17"]


def digest(path):
    with path.open("rb") as file:
        h = sha256()
        for block in iter(lambda:file.read(2**20),b""):
            h.update(block)
        return h.hexdigest()


def summarize(text):
    rounds = {}
    for line in text.splitlines():
        cycle,arm,*times = line.split("\t")
        cycle,arm = int(cycle),int(arm)
        prefix,full,gate_start,up_done,down_start,end = map(float,times)
        assert 0 < prefix <= full and 0 < gate_start <= up_done <= down_start <= end
        assert gate_start >= (prefix if arm==3 else full)-0.03 and down_start >= full-0.03
        r = rounds.setdefault(cycle,{})
        assert arm == ORDERS[cycle%4][len(r)]
        r[ARMS[arm]] = dict(prefix_ms=prefix,full_copy_ms=full,gate_start_ms=gate_start,
            activated_ms=up_done,down_start_ms=down_start,end_ms=end,
            down_copy_gate_up_interval_overlap_ms=max(0,min(full,up_done)-max(prefix,gate_start)))
    assert set(rounds)==set(range(1,17)) and all(set(v)==set(ARMS) for v in rounds.values())
    result={}
    for name,cycles in (("first",range(1,9)),("held_back",range(9,17)),("all",range(1,17))):
        result[name] = dict(median_total_ms={arm:median(rounds[c][arm]["end_ms"] for c in cycles) for arm in ARMS},
            paired_gain_ms={arm:median(rounds[c][arm]["end_ms"]-rounds[c]["ordered_overlap"]["end_ms"]
                                       for c in cycles) for arm in ARMS[:-1]},
            median_overlap_ms=median(rounds[c]["ordered_overlap"]["down_copy_gate_up_interval_overlap_ms"] for c in cycles))
    return dict(rounds=rounds,summary=result)


def run(identity):
    out = RESULTS/HERE.name
    out.mkdir(exist_ok=True)
    def save(name,data):
        with tempfile.NamedTemporaryFile("w",dir=out,delete=False) as f:
            json.dump(dict(package_sha256=identity,**data),f,indent=2)
            f.write("\n")
        Path(f.name).replace(out/(name+".json"))
    try:
        assert digest(HERE/"files.json")==identity
        for name,h in json.loads((HERE/"files.json").read_bytes()).items():
            assert digest(HERE/name)==h
        fixture=json.loads((HERE/"operator-fixtures.json").read_bytes())
        assert digest(HERE/"native_swiglu.cuh")==fixture["activation_sha256"]
        query=["nvidia-smi","--query-gpu=name,uuid,pstate,clocks.current.memory,clocks.current.graphics",
               "--format=csv,noheader,nounits"]
        before=subprocess.check_output(query,text=True).strip()
        assert before.split(",")[0]=="NVIDIA RTX PRO 6000 Blackwell Server Edition"
        cases={}
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            binary=Path(tmp)/"operator"
            compiler="/usr/local/cuda/bin/nvcc"
            subprocess.run([compiler,*FLAGS,HERE/"operator.cu","-o",binary],check=True)
            build=digest(binary)
            save("plane-report",dict(phase="measuring",checkpoint=fixture["checkpoint"],binary_sha256=build))
            for filename,bank in fixture["banks"].items():
                assert digest(HERE/filename)==bank["sha256"]
                for users in (1,4):
                    gold=Path(tmp)/"native-output"
                    command=[binary,HERE/filename,str(bank["bits"]),str(users),gold]
                    result=summarize(subprocess.check_output(command,text=True,timeout=180))
                    pairs=4 if users==1 else 8
                    outputs=3*pairs*2304+users*8*4608
                    assert gold.stat().st_size==outputs*4
                    cases[f"{bank['bits']}bit_C{users}"]=dict(outputs_checked_per_trial=outputs,
                        native_output_sha256=digest(gold),transferred_bytes=bank["bytes"],**result)
        save("plane-report",dict(phase="complete",checkpoint=fixture["checkpoint"],
            nvcc=subprocess.check_output([compiler,"--version"],text=True).strip(),
            flags=FLAGS,binary_sha256=build,before=before,after=subprocess.check_output(query,text=True).strip(),
            cases=cases,scope="Four real experts per bank, deterministic per-user input and router weights. "
            "Times cover pinned H2D and the native ten-kernel projection/activation chain. "
            "Host packing, admission, rank reduction, KV and serving are outside the timed interval. "
            "Cross-stream overlap uses the gate-to-activation event interval including its internal kernel gaps."))
    except Exception:
        save("plane-error",dict(error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    run(sys.argv[1])
