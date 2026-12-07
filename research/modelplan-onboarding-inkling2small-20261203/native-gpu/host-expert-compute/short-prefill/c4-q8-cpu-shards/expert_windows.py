"""Locate routed expert work between the GPU router readback and rank reductions."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"c4-deferred-retained/cupti"))
from kernel_costs import common_time, duration, merged

SUM_KERNELS = ("ink2g_sum_kernel","ink2g_sum_bf16_kernel","ink2g_sum_indexed_kernel")


def events(data):
    rows = []
    lines = data.decode().splitlines()
    assert lines[-1] == "# end\tdropped=0\tmalformed=0"
    for line in lines[:-1]:
        begin,end,device,stream,direction,size,*tail = line.split("\t")
        assert device == "0" and int(begin) <= int(end)
        rows.append((int(begin),int(end),int(stream),int(direction),int(size),tail[-1]))
    return sorted(rows)


def layers(history, users):
    routes = [i for i,r in enumerate(history) if "ink2g_route_kernel" in r[-1]]
    assert len(routes) == 48, f"expected 48 routed layers, saw {len(routes)}"
    result = []
    for layer,(i,j) in enumerate(zip(routes,routes[1:]+[len(history)])):
        step = history[i:j]
        router = step[0]
        sums = [r for r in step if r[2] == router[2] and any(k in r[-1] for k in SUM_KERNELS)]
        assert sums, f"layer {layer}: missing native rank reduction"
        reads = [r for r in step if r[3] == 2 and r[4] == users*8*4 and router[1] <= r[0] and r[1] <= sums[0][0]]
        assert len(reads) == 1, f"layer {layer}: found {len(reads)} candidate top-eight ID transfers"
        ready,first,last = reads[0][1],sums[0][0],sums[-1][0]
        assert router[1] <= ready <= first <= last
        kernels,h2d,other = [],[],[]
        grouped = Counter()
        h2d_bytes,partial = 0,0
        # A copy on the other stream can straddle these boundaries. Charge its time
        # intersection and report that its bytes cannot be attributed to this interval.
        for start,end,_,kind,size,symbol in history:
            if end <= ready or start >= last:
                continue
            interval = (max(start,ready),min(end,last))
            if symbol != "memcpy":
                kernels.append(interval)
                grouped[symbol] += interval[1]-interval[0]
            elif kind == 1:
                h2d.append(interval)
                if (start,end) == interval:
                    h2d_bytes += size
                else:
                    partial += 1
            else:
                other.append(interval)
        kernel,h2d = merged(kernels),merged(h2d)
        overlap = common_time(kernel,h2d)
        idle = last-ready-duration(merged(kernel+h2d+other))
        assert idle >= 0
        result.append(dict(layer=layer,route_ns=router[0],route_readback_finished_ns=ready,
            first_reduction_ns=first,last_reduction_ns=last,reductions=len(sums),
            until_first_reduction_ms=(first-ready)/1e6,until_last_reduction_ms=(last-ready)/1e6,
            kernel_ms=duration(kernel)/1e6,H2D_ms=duration(h2d)/1e6,overlap_ms=overlap/1e6,
            idle_ms=idle/1e6,wholly_contained_H2D_bytes=h2d_bytes,partially_contained_H2D_calls=partial,
            most_active_kernels=[dict(symbol=k,ms=n/1e6) for k,n in grouped.most_common(3)]))
    return result


def analyze(raw, windows, users):
    history = events(raw)
    result = []
    for w in windows:
        rows = [r for r in history if w["start_ns"] <= r[0] < w["end_ns"]]
        assert all(r[1] <= w["end_ns"] for r in rows)
        if "h2d_bytes" in w:
            assert sum(r[4] for r in rows if r[3]==1 and r[-1]=="memcpy") == w["h2d_bytes"]
        result.append(dict(arm=w["arm"],position=w["position"],case=w.get("case"),
                           marker=w["marker"],layers=layers(rows,users)))
    return dict(activity_sha256=sha256(raw).hexdigest(),users=users,windows=result,
                scope="Observed GPU clock interval after router IDs reach the host and before first/last "
                      "routed rank reductions. Includes kernels, overlapping transfers and idle gaps. "
                      "Offloading ranks changes these same intervals; this is a baseline overlap "
                      "opportunity, not a guaranteed CPU deadline or attainable speedup.")


def check(archive, output):
    data = gzip.decompress(archive.read_bytes())
    history = events(data)
    window = dict(start_ns=history[0][0],end_ns=max(r[1] for r in history)+1,arm="historical-C8",position=None,marker=1)
    result = analyze(data,[window],8)
    measured = result["windows"][0]["layers"]
    assert sum(r["reductions"] for r in measured) == 49 and all(r["until_first_reduction_ms"]>0 for r in measured)
    bad = [r for r in history if not (r[3]==2 and r[4]==256)]
    try:
        layers(bad,8)
    except AssertionError as error:
        assert "top-eight ID transfers" in str(error)
    else:
        raise AssertionError("missing routing transfers passed")
    output.write_text(json.dumps(dict(activity_sha256=result["activity_sha256"],layers=len(measured),
        reductions=sum(x["reductions"] for x in measured),missing_router_rejected=True,
        historical_first_to_last_layer_ms=[measured[0]["until_first_reduction_ms"],measured[-1]["until_first_reduction_ms"]],
        scope="C8 archived genuine CUDA trace used to validate parser only."),indent=2)+"\n")


if __name__ == "__main__":
    check(*map(Path,sys.argv[1:]))
