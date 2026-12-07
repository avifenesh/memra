"""Partition GPU gaps and price layer-local overlap after the measured solo projection change."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c4-q8-grouped-retained"))
from idle_by_stage import classify, events
sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from route_budget import price_window


def read(path):
    return json.loads(path.read_bytes())


def price():
    archive = HERE/"expert-windows.tsv.gz"
    source = read(HERE/"expert-window-source.json")
    assert sha256(archive.read_bytes()).hexdigest() == source["archive_sha256"]
    tsv = gzip.decompress(archive.read_bytes())
    assert sha256(tsv).hexdigest() == source["extracted"]
    reportfile = HERE/"c1-trace.json"
    report = read(reportfile)
    proof = read(HERE/"original-client-check.json")
    assert sha256(reportfile.read_bytes()).hexdigest() == proof["report_sha256"]
    assert report["activity"]["activity_sha256"] == source["full"]
    history = events(tsv)
    sources = {}
    for line in tsv.decode().splitlines():
        vals = line.split("\t")
        if len(vals) == 8 and vals[-1] == "memcpy" and vals[4] == "1":
            key = tuple(int(vals[i]) for i in (0,1,3,5))
            assert key not in sources and vals[6] in {"pinned","pageable"}
            sources[key] = vals[6]
    regions = read(HERE/"expert-windows.json")
    assert regions["source_activity_sha256"] == source["full"] and regions["users"] == 1
    region_by_id = {w["marker"]: w for w in regions["windows"]}
    rate = read(SHORT/"c4-q8-joint-shortlist/joint-ceiling.json")["rates_GB_s"]["registered_host_copy_replay"]
    result = {}
    for arm in ("stock","tuned"):
        phases = []
        for step in report["activity"]["steps"]:
            if step["arm"] != arm:
                continue
            idle = classify(step,history,sources,users=1)
            window = price_window(step,region_by_id[step["marker"]],history,{"registered":rate})
            traffic = {}
            for fraction in (1.0,0.9,0.8):
                local_ms = fraction * window["kernels_outside_routed_windows_ms"] + sum(
                    max(fraction * layer["routed_kernels_ms"], layer["expert_bytes"]/(rate*1e6))
                    for layer in window["layers"])
                if fraction == 1:
                    assert abs(local_ms-window["optimistic_step_ms"]["registered"]) < 1e-6
                traffic[str(fraction)] = None if fraction*window["kernel_only_ms"] > 25 else max(0,local_ms-25)*rate*1e6
            phases.append(dict(case=step["case"], position=step["position"], expert_copy_bytes=window["expert_bytes"],
                               expert_copy_calls=window["upload_calls"], serialized_gpu_ms=window["kernel_only_ms"],
                               ideal_layer_overlap_ms=window["optimistic_step_ms"]["registered"],
                               existing_copy_service_overlap_ms=window["optimistic_step_ms"]["observed_copy_duration"],
                               min_removed_expert_bytes_for_40_by_kernel_fraction=traffic, idle=idle))
        assert len(phases) == 4
        labels = set().union(*(s["idle"]["idle_by_stage_ms"] for s in phases))
        result[arm] = dict(windows=phases,mean_idle_by_stage_ms={label: mean(
            s["idle"]["idle_by_stage_ms"].get(label,0) for s in phases) for label in sorted(labels)},
            ideal_layer_overlap_tok_s=1000/mean(s["ideal_layer_overlap_ms"] for s in phases),
            existing_copy_service_overlap_tok_s=1000/mean(s["existing_copy_service_overlap_ms"] for s in phases))
    return dict(checkpoint=report["checkpoint"],full_activity_sha256=source["full"],
                report_sha256=proof["report_sha256"], registered_host_GB_s=rate, arms=result,
                scope="Eight instrumented short-context steps. Idle bins locate empty GPU intervals relative to route readback and expert DMA. "
                      "The overlap scenario keeps each layer's weights, kernels and ordering, and removes CPU gaps.")


if __name__ == "__main__":
    print(json.dumps(price(), indent=2))
