"""Locate routed expert work between the GPU router readback and rank reductions."""

from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations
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
    routes = [i for i,r in enumerate(history)
              if "ink2g_route_kernel" in r[-1] or "inkling_router_topk" in r[-1]]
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
    signatures = {}
    counter_keys = ("expert_upload_bytes","expert_upload_calls","expert_cache_hits","expert_cache_misses")
    for w in windows:
        rows = [r for r in history if w["start_ns"] <= r[0] < w["end_ns"]]
        assert all(r[1] <= w["end_ns"] for r in rows)
        if "h2d_bytes" in w:
            assert sum(r[4] for r in rows if r[3]==1 and r[-1]=="memcpy") == w["h2d_bytes"]
        measurements = layers(rows,users)
        expert_ms = sum(l["until_last_reduction_ms"] for l in measurements)
        wall = (w["end_ns"]-w["start_ns"])/1e6
        assert 0 < expert_ms <= wall
        spans = [(l["route_readback_finished_ns"],l["last_reduction_ns"]) for l in measurements]
        assert all(b<=c for (_,b),(c,_) in zip(spans,spans[1:]))
        categories = {}
        kernels = Counter()
        for start,end,_,direction,_,symbol in rows:
            if symbol != "memcpy":
                kernels[symbol] += end-start
        for symbol in kernels:
            times = merged([(r[0],r[1]) for r in rows if r[-1]==symbol])
            inside = common_time(spans,times)
            categories[symbol] = dict(inside_expert_ms=inside/1e6,outside_expert_ms=(duration(times)-inside)/1e6)
        result.append(dict(arm=w["arm"],position=w["position"],case=w.get("case"),marker=w["marker"],
            whole_grant_ms=wall,expert_intervals_ms=expert_ms,remaining_intervals_ms=wall-expert_ms,layers=measurements,
            kernels_by_region=categories))
        if users == 4:
            signature = [w[k] for k in ("input","output","starting_positions")]
            result[-1]["expert_work"] = {k:w["counters"].get(k) for k in counter_keys}
            if w["position"] in signatures:
                assert signature == signatures[w["position"]]
            signatures[w["position"]] = signature
    comparisons = []
    def compare(left,right):
        deltas = [(a["until_last_reduction_ms"]-b["until_last_reduction_ms"],a["layer"])
                  for a,b in zip(left["layers"],right["layers"])]
        expert = left["expert_intervals_ms"]-right["expert_intervals_ms"]
        remaining = left["remaining_intervals_ms"]-right["remaining_intervals_ms"]
        total = left["whole_grant_ms"]-right["whole_grant_ms"]
        changed = [k for k in counter_keys if left["expert_work"][k] is None or
                   left["expert_work"][k]!=right["expert_work"][k]]
        assert abs(sum(d for d,_ in deltas)-expert)<1e-6 and abs(total-expert-remaining)<1e-6
        return dict(position=left["position"],before=left["arm"],after=right["arm"],
            differing_or_unavailable_expert_work=changed,whole_grant_ms_saved=total,
            expert_ms_saved=expert, remaining_ms_saved=remaining,
            per_layer_expert_ms_saved=[dict(layer=i,ms=d) for d,i in sorted(deltas,reverse=True)])
    if users==4:
        by_key={(w["arm"],w["position"]):w for w in result}
        arms = list(dict.fromkeys(w["arm"] for w in result))
        assert len(by_key) == len(result)
        pairs = list(combinations(arms, 2))
        if pairs:
            primary = (arms[0], arms[-1])
            pairs.remove(primary)
            pairs.insert(0, primary)
        for pos in signatures:
            for left,right in pairs:
                comparisons.append(compare(by_key[left,pos],by_key[right,pos]))
    return dict(activity_sha256=sha256(raw).hexdigest(),users=users,windows=result,matched_comparisons=comparisons,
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
    base = window["start_ns"]
    length = window["end_ns"]-base
    controls, all_rows = [], []
    for n,arm in enumerate(("default","five_shapes","six_shapes")):
        start = base+n*4*length
        factor = 3-n
        marker = dict(start_ns=start,end_ns=start+factor*length,position=34,marker=n+1,arm=arm,input=[1],
            output=[2],starting_positions=[50],counters=dict(expert_upload_bytes=1,expert_upload_calls=1+n//2,
            expert_cache_hits=1,expert_cache_misses=2))
        controls.append(marker)
        for a,b,s,d,size,symbol in history:
            all_rows.append(f"{start+(a-base)*factor}\t{start+(b-base)*factor}\t0\t{s}\t{d}\t"
                            f"{128 if d==2 and size==256 else size}\t{symbol}\n")
    cloned = "".join(all_rows).encode()+b"# end\tdropped=0\tmalformed=0\n"
    checked = analyze(cloned,controls,4)["matched_comparisons"]
    assert len(checked)==3 and checked[0]["differing_or_unavailable_expert_work"]==["expert_upload_calls"]
    assert not checked[1]["differing_or_unavailable_expert_work"] and abs(checked[0]["whole_grant_ms_saved"]-2*length/1e6)<1e-6
    assert abs(checked[0]["expert_ms_saved"]-2*result["windows"][0]["expert_intervals_ms"])<1e-6
    output.write_text(json.dumps(dict(activity_sha256=result["activity_sha256"],layers=len(measured),
        reductions=sum(x["reductions"] for x in measured),missing_router_rejected=True,
        synthetic_comparisons=len(checked),changed_work_identified=True,
        historical_first_to_last_layer_ms=[measured[0]["until_first_reduction_ms"],measured[-1]["until_first_reduction_ms"]],
        scope="C8 archived genuine CUDA trace used to validate parser only."),indent=2)+"\n")


if __name__ == "__main__":
    check(*map(Path,sys.argv[1:]))
