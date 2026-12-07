"""Seal real-data costs, attributed native traffic, and the offline compiler receipts."""
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from run import ORDERS, parse
from layout import generate
import tempfile

HERE=Path(__file__).resolve().parent


def qualify():
    cost_path=HERE.parent/"c4-q8-expert-products/product-costs.json"
    cost=json.loads(cost_path.read_bytes())
    geometry=json.loads((HERE.parent/"c4-q8-plane-uploads/plane-geometry.json").read_bytes())
    assert cost["checkpoint"]==geometry["checkpoint"]
    profile=[]
    for s in cost["steps"]:
        if s["arm"]!="pinned":continue
        buckets={3:dict(gate=0,up=0,down=0),4:dict(gate=0,up=0,down=0)}
        for layout,layer in zip(geometry["layer_bytes"],s["layers_ns"],strict=True):
            bits=layout[0][0]*8//(4608*2304)
            for role in buckets[bits]:buckets[bits][role]+=layer[role]/1e6
        assert all(abs(sum(x[r] for x in buckets.values())-s["times_ms"][r])<1e-6 for r in ("gate","up","down"))
        profile.append(dict(position=s["position"],tiles=s["tiles"],milliseconds=buckets))
    assert len(profile)==3
    build=(HERE/"build.log").read_text()
    resources={}
    for symbol,regs,smem in re.findall(r"Compiling entry function '([^']+)'[^\n]*\n[^\n]*\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info    : Used (\d+) registers, used 1 barriers, (\d+) bytes smem",build):
        if "fixed_product" in symbol or "selected_productILb0ELb1" in symbol:
            resources[symbol]=dict(registers=int(regs),shared_bytes=int(smem))
    assert len(resources)==7
    parents=HERE.parent/"c4-q8-plane-uploads"
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/"kernel.cu"
        generate(parents/"exl3_mcg.cu",out)
        assert out.read_bytes()==(HERE/"layout_native.cu").read_bytes()
    data=json.loads((HERE/"cpu-layout.json").read_bytes())["fields"]
    assert len(data)==48 and len({r["field"] for r in data})==24
    timings={str(group):median(r["bytes"]/r["median_copy_ms"]/1e6 for r in data if r["group"]==group) for group in (1,8)}
    lines=[f"{role}\t{pairs}\t{cold}\t{i}\t{arm}\t{1 if cold else 24}\t1.0" for role in range(3)
           for pairs in (1,4,8) for cold in (0,1) for i in range(16) for arm in ORDERS[i%4]]
    assert len(parse("\n".join(lines)))==18
    for bad in (lines[:-1],lines[::-1]):
        try:parse("\n".join(bad))
        except (AssertionError,IndexError):continue
        raise AssertionError("bad timing accepted")
    names=("cpu-layout.json","probe.cu","layout_native.cu","packed_tile_index.cuh","run.py")
    return dict(checkpoint=cost["checkpoint"],native_activity_sha256=cost["source_activity_sha256"],
                product_cost_sha256=sha256(cost_path.read_bytes()).hexdigest(),profile=profile,
                resources=resources,development_cpu_median_repack_GB_s=timings,
                sources_sha256={n:sha256((HERE/n).read_bytes()).hexdigest() for n in names})


if __name__=="__main__":
    print(json.dumps(qualify(),indent=2))
