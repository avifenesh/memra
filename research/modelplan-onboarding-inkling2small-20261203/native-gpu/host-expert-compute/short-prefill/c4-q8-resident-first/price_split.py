"""Match bulk pageable uploads to the actual routed-product tiles in the pinned serving trace."""

import json
from pathlib import Path
import sys


def price(short):
    traffic = json.loads((short / "c4-q8-grouped-retained/pageable-fallback.json").read_bytes())
    products = json.loads((short / "c4-q8-expert-products/product-costs.json").read_bytes())
    intervals = json.loads((short / "c4-q8-expert-products/route-timeline.json").read_bytes())
    assert traffic["activity_sha256"] == products["source_activity_sha256"] == intervals["activity_sha256"]
    assert traffic["package_sha256"] == products["package_sha256"] == intervals["package_sha256"]
    steps = []
    pinned = {s["position"]:s["layers_ns"] for s in products["steps"] if s["arm"] == "pinned"}
    zones = {s["position"]:s["routed_layers_ms"] for s in intervals["steps"] if s["arm"] == "pinned"}
    for sample in traffic["steps"]:
        pos = sample["position"]
        layers = []
        for layer, (copy, work, window) in enumerate(zip(sample["layers"], pinned[pos], zones[pos], strict=True)):
            # All pageable metadata in an entire grant is below this threshold.
            if copy["before_first_bytes"] <= sample["other_pageable_bytes"]:
                continue
            prior_kernel_ms = sum(work[role] for role in ("gate", "up", "activation", "down")) / 1e6
            copy_ms = copy["before_first_ns"] / 1e6
            layers.append(dict(layer=layer, tiles=work["tiles"], pageable_bytes=copy["before_first_bytes"],
                pageable_ms=copy_ms, prior_tile_ms=prior_kernel_ms, prior_routed_idle_ms=window["idle"],
                overlap_ms_at_original_kernel_cost=min(prior_kernel_ms, copy_ms)))
        assert layers and sum(l["pageable_bytes"] for l in layers) >= sample["residual_expert_bytes"]
        assert all(l["tiles"] == 1 for l in layers)
        steps.append(dict(position=pos, bulk_layers=len(layers), residual_expert_GB=sample["residual_expert_bytes"]/1e9,
            bulk_pageable_ms=sum(l["pageable_ms"] for l in layers),
            overlap_ms_at_original_kernel_cost=sum(l["overlap_ms_at_original_kernel_cost"] for l in layers),
            original_routed_idle_ms=sum(l["prior_routed_idle_ms"] for l in layers), layers=layers))
    return dict(checkpoint=traffic["checkpoint"], package_sha256=traffic["package_sha256"],
                activity_sha256=traffic["activity_sha256"], steps=steps,
                scope="Three physical CUDA grants. Every layer with a pre-product pageable transfer exceeding total metadata in a grant used a single gate/up/activation/down tile. The overlap budget uses the entire original tile duration and excludes new wave launches, descriptors and host scheduling.")


if __name__ == "__main__":
    print(json.dumps(price(Path(sys.argv[1])), indent=2))
