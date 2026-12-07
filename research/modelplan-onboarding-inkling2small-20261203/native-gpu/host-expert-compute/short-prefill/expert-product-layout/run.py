"""Profile the selected expert products on four real experts of each checkpoint precision."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import traceback

HERE=Path(__file__).resolve().parent
BASE=Path("/data/workspace/inkling-small")
PARENT="f3d752310c9d8f5429a61df053254e120d1d8ce17f4785172cead80ce46a3ae7"
NAMES=("native","fixed_native","output_major","output_group8")
ORDERS=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))


def digest(p):
    with p.open("rb") as f:
        h=sha256()
        for data in iter(lambda:f.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def parse(text):
    rows={}
    for line in text.splitlines():
        part,pairs,cold,cycle,arm,reps,ms=line.split("\t")
        part,pairs,cold,cycle,arm,reps=map(int,(part,pairs,cold,cycle,arm,reps))
        assert part in (0,1,2) and pairs in (1,4,8) and cold in (0,1)
        assert reps==(1 if cold else 24) and 0<float(ms)<1000
        name=f"{('gate','up','down')[part]}_{pairs}pairs_{'cold' if cold else 'warm'}"
        cycle_data=rows.setdefault(name,{}).setdefault(cycle,{})
        assert arm==ORDERS[cycle%4][len(cycle_data)]
        cycle_data[NAMES[arm]]=float(ms)*1000/reps
    assert len(rows)==18
    result={}
    for case,cycles in rows.items():
        assert set(cycles)==set(range(16)) and all(set(x)==set(NAMES) for x in cycles.values())
        halves={}
        for label,interval in (("first",range(8)),("held_back",range(8,16))):
            halves[label]={name:dict(median_us=median(cycles[i][name] for i in interval),
                paired_speedup_vs_native=median(cycles[i]["native"]/cycles[i][name] for i in interval),
                paired_speedup_vs_fixed=median(cycles[i]["fixed_native"]/cycles[i][name] for i in interval))
                for name in NAMES}
        result[case]=dict(raw_us=cycles,halves=halves)
    return result


def run(identity):
    out=BASE/"results"/HERE.name
    out.mkdir(exist_ok=True)
    def save(name,obj):
        with tempfile.NamedTemporaryFile("w",dir=out,delete=False) as f:
            json.dump(dict(package_sha256=identity,**obj),f,indent=2)
            f.write("\n")
        Path(f.name).replace(out/(name+".json"))
    try:
        assert digest(HERE/"files.json")==identity
        for n,h in json.loads((HERE/"files.json").read_bytes()).items(): assert digest(HERE/n)==h
        parent=BASE/"engine"/("memra-mel-c4-q8-plane-uploads-"+PARENT[:16])
        assert digest(parent/"files.json")==PARENT
        fixture=json.loads((parent/"operator-fixtures.json").read_bytes())
        assert digest(parent/"operator-fixtures.json")==json.loads((parent/"files.json").read_bytes())["operator-fixtures.json"]
        proof=json.loads((HERE/"cpu-layout.json").read_bytes())
        assert proof["checkpoint"]==fixture["checkpoint"]
        specs={(r["field"],r["group"]):r for r in proof["fields"]}
        query=["nvidia-smi","--query-gpu=name,uuid,pstate,clocks.current.memory,clocks.current.graphics","--format=csv,noheader,nounits"]
        before=subprocess.check_output(query,text=True).strip()
        assert before.split(",")[0]=="NVIDIA RTX PRO 6000 Blackwell Server Edition"
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            prog=Path(tmp)/"probe"
            compiler="/usr/local/cuda/bin/nvcc"
            flags=["-O3","-std=c++17","-arch=sm_120","-Xptxas=-v"]
            compiled=subprocess.run([compiler,*flags,HERE/"probe.cu","-o",prog],capture_output=True,text=True)
            if compiled.returncode: raise RuntimeError(compiled.stderr[-4000:])
            (out/"rtx-compile.log").write_text(compiled.stderr)
            cases={}
            for name,bank in fixture["banks"].items():
                assert digest(parent/name)==bank["sha256"]
                layout=Path(tmp)/"transformed-weights"
                raw=subprocess.check_output([prog,parent/name,str(bank["bits"]),layout],text=True,timeout=180)
                # C++ writes role, layout group, expert order. The oracle uses independent array strides.
                with layout.open("rb") as packed:
                    for part in ("w1","w3","w2"):
                        keys=[r["key"] for r in bank["fields"] if r["key"].endswith("."+part+".trellis")]
                        assert len(keys)==4
                        for group in (1,8):
                            for key in keys:
                                spec=specs[key,group]
                                assert sha256(packed.read(spec["bytes"])).hexdigest()==spec["output_sha256"]
                    assert packed.read(1)==b""
                cases[str(bank["bits"])]=parse(raw)
            save("product-report",dict(phase="complete",checkpoint=fixture["checkpoint"],cases=cases,
                before=before,after=subprocess.check_output(query,text=True).strip(),native_sha256=digest(prog),
                compile_log_sha256=digest(out/"rtx-compile.log"),compiler=subprocess.check_output([compiler,"--version"],text=True),
                physical_layouts_verified=len(specs),scope="Kernel-only timing with deterministic rotated FP32 inputs, actual checkpoint weights, "
                "one/four/eight pairs and up to four unique experts. Cold trials scan three L2 capacities before each launch. "
                "Hardware hit rates and end-to-end serving are unmeasured."))
    except Exception:
        save("product-error",dict(error=traceback.format_exc()))
        raise


if __name__=="__main__":
    run(sys.argv[1])
