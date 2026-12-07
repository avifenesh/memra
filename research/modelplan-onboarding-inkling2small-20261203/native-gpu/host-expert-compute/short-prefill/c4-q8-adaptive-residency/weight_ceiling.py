"""Price the expanded warm-cache oracle against physical packed matrix and expert extents."""

from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def run(short, headers, packdir, frontier):
    sys.path[:0] = [str(short/"device-read-bandwidth"), str(short/"kv-c4-k8v5/cache-retention")]
    from weight_footprint import sizes, price, read, digest, warm_miss_counts
    from oracle import min_reads
    roof = read(short/"device-read-bandwidth/weight-footprint.json")
    fixed_report = read(frontier)
    ledger_path = short/"c4-shard-backing/control/range-ledger.json"
    fixture = short/"kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    packed, config = packdir/"all.json", packdir/"config.json"
    for source in (ledger_path, fixture, packed, config):
        assert digest(source) == roof["source_sha256"][source.name]
    frontier_path = short/"c4-q8-adaptive-residency/static/mean_4GiB-policy.json"
    layout = read(frontier_path)
    assert digest(frontier_path) == read(short/"c4-q8-adaptive-residency/static/static.json")["arms"]["mean_4GiB"]["native_policy_sha256"]
    full, dense, head, _ = sizes(headers, read(ledger_path), read(packed), read(config)["text_config"]["unpadded_vocab_size"])
    assert (dense.sum() + head["upper_bytes"]) / 1e9 == roof["dense_and_emitted_logit_head_GB"]
    nominal = roof["nominal_device_GB_s"]
    registered = fixed_report["registered_bandwidth_GB_s"]
    routed = read(short/"c4-q8-scaling/routed-layer-ceilings.json")
    line = routed["rates_GB_s"]["pcie_line_rate"]
    with np.load(fixture,allow_pickle=False) as f:
        routes = f["rows"][f["indexes"]].transpose(0,1,3,2,4).reshape(33,63,48,32)[:,33:]
        stock = [set(np.flatnonzero(row==0)) for row in f["host_bytes"]]
        stock_caps, names = f["slots"], f["names"].tolist()
    def measure(grants, fixed, caps):
        expert, host = np.zeros((30,48),np.int64), np.zeros((30,48),np.int64)
        for layer in range(48):
            assert full[layer].min() == full[layer].max()
            selected = [set(map(int,step)) for step in grants[:,layer]]
            cold = [s-set(fixed[layer]) for s in selected]
            misses = warm_miss_counts(cold, int(caps[layer]))
            assert sum(misses) == min_reads(cold, int(caps[layer]), warm=True)
            expert[:,layer] = [len(s)*full[layer,0] for s in selected]
            host[:,layer] = np.asarray(misses)*full[layer,0]
        return expert, host
    expert, host = measure(routes[names.index("synchronous")], stock, stock_caps)
    control = roof["scenarios"]["perfect_foresight_warm_slots"]["prices"]["manufacturer_nominal/registered_host_copy_replay"]
    assert price(dense,head["upper_bytes"],expert,host,nominal,registered) == control
    cases = {}
    for name, grants in zip(names,routes,strict=True):
        expert, host = measure(grants,layout["device_resident_ids"],layout["borrowed_decode_cache_slots"][-1])
        assert host.sum() == fixed_report["layouts"]["expanded"]["per_offset"][name]["warm_late_floor_bytes"]
        cases[name] = {k:price(dense,head["upper_bytes"],expert,host,nominal,rate)
                       for k,rate in (("measured_registered",registered),("encoded_line_rate",line))}
    medians = {k:{metric:float(np.median([v[k][metric] for v in cases.values()])) for metric in
                  ("route_before_transfer_agg_tok_s","overlap_across_layers_agg_tok_s")} for k in cases["synchronous"]}
    solo = routed["solo"]
    assert solo["checkpoint"] == fixed_report["checkpoint"] and solo["users"] == 1
    single_bytes = 8 * full[:,0]
    assert all(np.isclose(single_bytes.sum()/1e9, x, rtol=1e-12) for x in roof["solo_selected_expert_GB_per_step"])
    solo_windows = []
    for window in solo["windows"]:
        host = np.asarray([l["expert_bytes"] for l in window["layers"]])
        assert host.size == 48 and host.sum() == window["expert_bytes"]
        result = dict(case=window["case"], position=window["position"], host_bytes=window["expert_bytes"])
        for k,rate in (("measured_registered",registered),("encoded_line_rate",line)):
            times = price(dense,head["upper_bytes"],single_bytes[None,:],host[None,:],nominal,rate)
            result[k] = dict(route_before_transfer_ms=times["route_before_transfer_mean_ms"],
                             overlap_across_layers_ms=times["overlap_across_layers_mean_ms"])
        solo_windows.append(result)
    solo_rates = {k:{m.replace("_ms","_solo_tok_s"):1000/float(np.mean([w[k][m] for w in solo_windows]))
                     for m in ("route_before_transfer_ms","overlap_across_layers_ms")}
                  for k in ("measured_registered","encoded_line_rate")}
    return dict(checkpoint=fixed_report["checkpoint"], source_sha256={p.name:digest(p) for p in (
        frontier,frontier_path,short/"device-read-bandwidth/weight-footprint.json",short/"device-read-bandwidth/weight_footprint.py",
        short/"c4-q8-scaling/routed-layer-ceilings.json",Path(__file__))}, stock_synchronous_reproduced=True,
        expanded_slots=765, nominal_VRAM_GB_s=nominal, medians=medians, cases=cases,
        measured_solo_routes=dict(current_shortlist_placements=True, windows=solo_windows, rates=solo_rates), scope=roof["scope"] +
        " Here the expanded layout is priced on 33 correlated offsets. The future-aware schedule minimizes bytes, "
        "not elapsed time across heterogeneous kernels. Timing assumes ideal bandwidth for packed dense matrices and one "
        "read of each distinct expert. Solo uses the actual traced upload bytes and current placements. The reported values are execution scenarios.")


if __name__ == "__main__":
    short,headers,packdir,frontier,dest = map(Path,sys.argv[1:])
    dest.write_text(json.dumps(run(short,headers,packdir,frontier),indent=2,allow_nan=False)+"\n")
