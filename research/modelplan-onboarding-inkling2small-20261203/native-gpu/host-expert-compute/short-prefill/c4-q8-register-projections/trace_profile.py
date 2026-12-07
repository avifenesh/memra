"""Attribute four-row native projections within all routed layers of the eight-rule trace."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
LANE = HERE.parent / "c4-q8-residual-projections"


def read(p):
    return json.loads(p.read_bytes())


def analyze():
    serving = read(LANE / "c4-cold-router.json")
    archive = LANE / "expert-windows.tsv.gz"
    proof = read(LANE / "expert-window-source.json")
    regions = read(LANE / "expert-windows.json")
    activity = serving["trace"]["activity"]
    assert serving["phase"] == "complete" and serving["quality"]["eight"]["measured_quality_preserved"]
    assert len(serving["rules"]["eight"]) == 8
    raw = gzip.decompress(archive.read_bytes())
    assert sha256(archive.read_bytes()).hexdigest() == proof["archive_sha256"]
    assert sha256(raw).hexdigest() == proof["extracted"] == regions["activity_sha256"]
    assert proof["full"] == regions["source_activity_sha256"] == activity["activity_sha256"]
    roles = ("query", "gate", "grouped_attention", "output", "router")
    launches = []
    for line in raw.splitlines()[:-1]:
        lo, hi, _, _, _, _, *tail = line.split(b"\t")
        symbol = tail[-1]
        if b"ink2g_bf16_shared_rows_kernelILi4ELi0ELb0" in symbol:
            launches.append((int(lo), int(hi), "single"))
        elif b"ink2g_grouped_shared_rows_kernelILi4" in symbol:
            launches.append((int(lo), int(hi), "grouped"))
    launches.sort()
    results = []
    for step, region in zip(activity["steps"], regions["windows"]):
        if step["arm"] != "eight":
            continue
        assert region["arm"] == "eight" and region["marker"] == step["marker"]
        lower = step["start_ns"]
        layers = []
        for layer in region["layers"]:
            chosen = [(kind, (hi-lo)/1e6) for lo, hi, kind in launches if lower <= lo < layer["route_ns"] and hi <= layer["route_ns"]]
            assert [v[0] for v in chosen] == ["single", "single", "grouped", "single", "single"]
            layers.append(dict(zip(roles, [ms for _, ms in chosen])))
            lower = layer["last_reduction_ns"]
        (head,) = [(hi-lo)/1e6 for lo, hi, kind in launches if lower <= lo < step["end_ns"] and kind == "single"]
        assert len(layers) == 48
        total = {role: sum(l[role] for l in layers) for role in roles}
        (standalone,) = [k for k in step["kernels_by_time"] if "ink2g_bf16_shared_rows_kernel<4, 0, false>" in k["kernel"]]
        (grouped,) = [k for k in step["kernels_by_time"] if "ink2g_grouped_shared_rows_kernel<4>" in k["kernel"]]
        assert standalone["calls"] == 193 and grouped["calls"] == 48
        assert abs(sum(v for k,v in total.items() if k != "grouped_attention") + head - standalone["milliseconds"]) < 1e-6
        assert abs(total["grouped_attention"] - grouped["milliseconds"]) < 1e-6
        results.append(dict(marker=step["marker"], position=step["position"], total_ms=dict(total, vocabulary=head), layers=layers))
    assert [s["position"] for s in results] == [34, 36]
    roles_ms = {role: mean(s["total_ms"][role] for s in results) for role in (*roles,"vocabulary")}
    targeted = {k: roles_ms[k] for k in ("query","gate","output","router")}
    return dict(checkpoint=serving["checkpoint"], full_activity_sha256=proof["full"], windows=results,
                mean_ms=roles_ms, targeted_mean_ms=sum(targeted.values()), targeted_roles_ms=targeted,
                method="The four-user dispatcher iterates the layer's query and gate projections in native order, "
                "dispatches the remaining grouped jobs, then projects attention output and router logits. "
                "All launches are bounded by the preceding rank reduction and this layer's router launch. "
                "The final shared-row launch is the vocabulary head.")


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
