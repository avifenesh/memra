"""Account for the transfer and arithmetic that share each routing-to-reduction interval."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report():
    run = HERE/"c4-cold-router.json"
    layer_path = HERE/"expert-windows.json"
    r, layers = [json.loads(p.read_bytes()) for p in (run,layer_path)]
    activity = r["trace"]["activity"]
    assert r["quality"]["six_shapes"]["measured_quality_preserved"]
    assert activity["activity_sha256"] == layers["source_activity_sha256"]
    records=[]
    for step in activity["steps"]:
        if step["arm"]!="six_shapes":
            continue
        region = next(w for w in layers["windows"] if w["marker"]==step["marker"])
        assert region["arm"]==step["arm"] and region["position"]==step["position"]
        by_source={}
        for source in step["h2d_by_stream_and_source"]:
            assert source["source"] not in by_source
            by_source[source["source"]]=dict(**source,
                active_GB_s=source["bytes"]/(source["active_ms"]*1e6))
        paged,pinned=by_source["pageable"],by_source["pinned"]
        assert paged["with_kernels_ms"]==0 and pinned["bytes"]==step["counters"]["gathered_upload_bytes"]
        priced=[]
        for layer in region["layers"]:
            room=min(layer["kernel_ms"],layer["H2D_ms"])-layer["overlap_ms"]
            assert room >= -1e-8
            priced.append(dict(layer=layer["layer"],overlap_room_ms=max(room,0),
                idle_ms=layer["idle_ms"],expert_interval_ms=layer["until_last_reduction_ms"]))
        records.append(dict(position=step["position"],wall_ms=step["wall_ms"],sources=by_source,
            expert_intervals_ms=region["expert_intervals_ms"],
            maximum_added_overlap_inside_same_expert_layers_ms=sum(l["overlap_room_ms"] for l in priced),
            idle_inside_expert_layers_ms=sum(l["idle_ms"] for l in priced),
            pageable_saved_ms_at_observed_pinned_rate=paged["active_ms"]-paged["bytes"]/(pinned["active_GB_s"]*1e6),
            layers_by_overlap_room=sorted(priced,key=lambda l:-l["overlap_room_ms"])))
    assert [v["position"] for v in records]==[34,36]
    return dict(checkpoint=r["checkpoint"],source_sha256={p.name:sha256(p.read_bytes()).hexdigest()
        for p in (run,layer_path)},positions=records,scope="CUPTI observed source classes, durations and bytes. "
        "Overlap room assumes ideal rescheduling of existing kernel and copy intervals between each "
        "layer's routing readback and last reduction. The bandwidth scenario assumes current pageable "
        "traffic could run at the measured pinned bandwidth. Neither scenario includes new staging "
        "work or establishes a serving speedup. The two potential savings need not add.")


if __name__=="__main__":
    (HERE/"transfer-costs.json").write_text(json.dumps(report(),indent=2)+"\n")
