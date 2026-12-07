"""Price overlap of projection-specific transfers and kernels within authentic expert tiles."""

from bisect import bisect_left, bisect_right
import gzip
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATTERN = ["rotate_in","product","rotate_out","rotate_in","product","rotate_out","activation","rotate_in","product","rotate_out"]


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def role(symbol):
    for text, name in (("rotateILb1","rotate_in"), ("rotateILb0","rotate_out"),
                       ("selected_product","product"), ("ink2g_swiglu_kernel","activation")):
        if text in symbol:
            return name
    return None


def simulate(ready, release, phases, kernels, fences=0):
    """One copy lane, one compute lane. Charge an explicit handoff before each additional phase."""
    dma_clock = release
    gpu_clock = ready
    for i, (copy, kernel) in enumerate(zip(phases,kernels,strict=True)):
        dma_clock += copy
        gpu_clock = max(dma_clock,gpu_clock) + (fences if i else 0) + kernel
    return gpu_clock


def analyze_tile(tile, copies, fields, ready):
    compute = [sum(end-start for start,end,_ in part) for part in (tile[:3],tile[3:7],tile[7:])]
    if not copies:
        return None
    copies.sort()
    assert all(x[1] <= y[0] for x,y in zip(copies,copies[1:]))
    durations = [0.,0.,0.]
    plane = [sum(line) for line in fields]
    size = sum(plane)
    pages = [r for r in copies if r[3] == "pageable"]
    pins = [r for r in copies if r[3] == "pinned"]
    assert len(pages)+len(pins)==len(copies)
    small = [r for r in pages if r[2] < size]
    packed_pages = [r for r in pages if r[2] >= size]
    assert len(small)%9 == 0
    for i, (lo,hi,amount,_) in enumerate(small):
        matrix,field = divmod(i%9,3)
        assert amount == fields[matrix][field], (i,amount,fields)
        durations[matrix] += hi-lo
    for lo,hi,amount,_ in pins+packed_pages:
        assert amount % size == 0
        for p,bytes_ in enumerate(plane):
            durations[p] += (hi-lo)*bytes_/size
    assert abs(sum(durations)-sum(hi-lo for lo,hi,_,_ in copies)) < 1e-5
    # Hold the final measured weight arrival fixed. Compress internal copy gaps towards
    # the end of the interval so host stalls cannot be credited as projection overlap.
    release = copies[-1][1] - sum(durations)
    assert copies[-1][1] <= tile[0][0]
    base = simulate(ready,release,[sum(durations)],[sum(compute)])
    alternatives = {}
    for name,copy_work,compute_work in (
        ("gate_up_then_down",[durations[0]+durations[1],durations[2]],[compute[0]+compute[1],compute[2]]),
        ("gate_then_up_then_down",durations,compute)):
        alternatives[name] = {}
        for cost_us in (0,2,5,10,25):
            saved = base - simulate(ready,release,copy_work,compute_work,fences=cost_us*1000)
            alternatives[name][str(cost_us)] = saved/1e6
        assert alternatives[name]["0"] >= -1e-9
    # A single retained fill transfers at most one expert. A terminal pinned
    # call larger than that must address a contiguous transient wave bank.
    # Leave every preceding transfer in place, including fixed-slot fills.
    last_start, last_end, last_size, last_kind = copies[-1]
    bank = None
    if last_kind == "pinned" and last_size > size:
        service = last_end - last_start
        down = service * plane[2] / size
        bulk = simulate(ready, last_start, [service], [sum(compute)])
        bank = dict(bytes=last_size, savings_ms={str(us): (bulk - simulate(
            ready, last_start, [service-down,down], [compute[0]+compute[1],compute[2]],
            fences=us*1000))/1e6 for us in (0,2,5,10,25)})
    return dict(amount_bytes=sum(v[2] for v in copies),pageable_bytes=sum(v[2] for v in pages),
                pinned_bytes=sum(v[2] for v in pins), packed_pageable_bytes=sum(v[2] for v in packed_pages),
                calls=len(copies), full_experts=sum(v[2] for v in copies)//size,
                copy_ms=[n/1e6 for n in durations], compute_ms=[n/1e6 for n in compute], savings_ms=alternatives,
                terminal_transient_bank=bank)


def study(name, filename, arm, geometry):
    lane = HERE.parent/name
    report = read(lane/filename)
    activity = report["activity"] if "activity" in report else report["trace"]["activity"]
    proof = read(lane/"expert-window-source.json")
    archive = lane/"expert-windows.tsv.gz"
    data = gzip.decompress(archive.read_bytes())
    assert digest(archive)==proof["archive_sha256"] and sha256(data).hexdigest()==proof["extracted"]
    assert activity["activity_sha256"]==proof["full"] and report["checkpoint"]==geometry["checkpoint"]
    trace = []
    lines = data.decode().splitlines()
    assert lines.pop()=="# end\tdropped=0\tmalformed=0" and len(lines)==proof["rows"]
    for line in lines:
        low,high,_,stream,direction,n,*tail = line.split("\t")
        trace.append((int(low),int(high),int(stream),int(direction),int(n),tail[-2] if len(tail)>1 else None,tail[-1]))
    trace.sort()
    regions = {w["marker"]:w for w in read(lane/"expert-windows.json")["windows"]}
    windows = []
    for step in activity["steps"]:
        if step["arm"]!=arm:
            continue
        region = regions[step["marker"]]
        physical = region["layers"]
        spans = [l["route_readback_finished_ns"] for l in physical]
        groups=[[] for _ in physical]
        for lo,hi,stream,kind,n,mem,sym in trace:
            if not step["start_ns"]<=lo<step["end_ns"]:
                continue
            product=role(sym) if kind==0 else None
            weight=kind==1 and n>=4096
            if not weight and not product:
                continue
            l=bisect_right(spans,lo)-1
            assert l>=0 and hi<=physical[l]["last_reduction_ns"]
            groups[l].append((lo,hi,product,mem,n))
        prices=[]
        for l,rows in enumerate(groups):
            work=[(lo,hi,tag) for lo,hi,tag,_,_ in rows if tag]
            assert len(work)%len(PATTERN)==0 and work
            tiles = [work[i:i+len(PATTERN)] for i in range(0,len(work),len(PATTERN))]
            assert all([tag for _,_,tag in tile]==PATTERN for tile in tiles)
            starts=[tile[0][0] for tile in tiles]
            payload=[[] for _ in tiles]
            for lo,hi,tag,mem,n in rows:
                if tag:
                    continue
                i=bisect_left(starts,hi)
                assert i<len(starts)
                payload[i].append((lo,hi,n,mem))
            for i,tile in enumerate(tiles):
                ready=spans[l] if i==0 else tiles[i-1][-1][1]
                value=analyze_tile(tile,payload[i],geometry["layer_bytes"][l],ready)
                if value:
                    prices.append(dict(layer=l,tile=i,tiles_in_layer=len(tiles),**value))
        bytes_=sum(p["amount_bytes"] for p in prices)
        assert bytes_==step["counters"]["expert_upload_bytes"]
        assert sum(p["calls"] for p in prices)==step["counters"]["expert_upload_calls"]
        # Use the one-tile subset as a separate result, without attribution to a later tile.
        savings={}
        for group,selected in (("all",prices),("one_tile_layers",[p for p in prices if p["tiles_in_layer"]==1])):
            savings[group]={method:{k:sum(p["savings_ms"][method][k] for p in selected) for k in ("0","2","5","10","25")}
                            for method in ("gate_up_then_down","gate_then_up_then_down")}
        banks=[p["terminal_transient_bank"] for p in prices if p["terminal_transient_bank"]]
        windows.append(dict(position=step["position"],case=step.get("case"),marker=step["marker"],uploaded_bytes=bytes_,
                            observed_wall_ms=step["wall_ms"],priced_tiles=len(prices),one_tile_layers=sum(p["tiles_in_layer"]==1 for p in prices),
                            terminal_transient_bank=dict(tiles=len(banks),bytes=sum(b["bytes"] for b in banks),
                                savings_ms={str(us):sum(b["savings_ms"][str(us)] for b in banks) for us in (0,2,5,10,25)}),
                            savings_ms=savings,tiles=prices))
    return dict(source_sha256=digest(lane/filename),trace_sha256=proof["full"],arm=arm,windows=windows)


def main():
    geom=read(HERE/"plane-geometry.json")
    result={}
    for tag,directory,report,arm in (("solo_shortlist","c1-q8-router","c1-trace.json","shortlist"),
                                     ("four_pinned","c4-q8-pinned-retained","c4-transfer.json","pinned"),
                                     ("four_eight_pageable","c4-q8-residual-projections","c4-cold-router.json","eight")):
        case=study(directory,report,arm,geom)
        result[tag]=case
    return dict(checkpoint=geom["checkpoint"],geometry_sha256=digest(HERE/"plane-geometry.json"),
                implementation_sha256=digest(Path(__file__)),results=result,
                scope="One-tile layers have unique consumers, while multi-tile layers assign a copy to the first following gate rotation. "
                "The model preserves the three ordered projections, rotations and activation, allows overlapping transfer with compute, "
                "and charges previous tile occupation through its last output rotation. It holds the original last weight arrival fixed. "
                "Pageable field-copy service uses original measured durations. Packed DMA service is prorated by matrix bytes. "
                "Actual stream, pinned staging, DMA scatter, event costs, bandwidth contention and host progress require a hardware trial. "
                "Per-tile modeled savings are relative to an identical bulk-copy schedule and do not establish end-to-end throughput.")


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
