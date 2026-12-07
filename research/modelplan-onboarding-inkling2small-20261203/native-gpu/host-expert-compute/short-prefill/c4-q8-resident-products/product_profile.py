"""Attribute every routed product and activation in a complete CUPTI grant to its layer."""

from bisect import bisect_right
from hashlib import sha256

PRODUCTS = ("selected", "selected_gate_up", "grouped", "grouped_gate_up")
SYMBOLS = {
    "selected": "selected_productILb0",
    "selected_gate_up": "selected_productILb1",
    "grouped": "routed_group_productI",
    "grouped_gate_up": "routed_gate_up_productI",
    "activation": "ink2g_swiglu_kernelILb1",
    "shortlist": "inkling_router_topkI",
    "router": "ink2g_route_kernelE",
    "scores": "ragged_q8_scoresE",
    "fold": "ragged_q8_foldE",
}


def read_windows(source, activity):
    steps = sorted(activity["steps"], key=lambda s: s["start_ns"])
    start = [s["start_ns"] for s in steps]
    assert all(a["end_ns"] <= b["start_ns"] for a, b in zip(steps, steps[1:]))
    matches = [[] for _ in steps]
    checksum = sha256()
    footer = False
    for line in source:
        checksum.update(line)
        assert not footer
        if line.startswith(b"#"):
            assert line.rstrip() == b"# end\tdropped=0\tmalformed=0"
            footer = True
            continue
        fields = line.rstrip().split(b"\t")
        assert len(fields) in (7, 8)
        if fields[4] != b"0":
            continue
        begin, end = map(int, fields[:2])
        i = bisect_right(start, begin) - 1
        if i < 0 or begin >= steps[i]["end_ns"]:
            continue
        assert end <= steps[i]["end_ns"] and end >= begin
        symbol = fields[-1].decode()
        roles = [key for key, fragment in SYMBOLS.items() if fragment in symbol]
        if roles:
            assert len(roles) == 1
            matches[i].append((begin, end, roles[0]))
    assert footer
    out = []
    for step, events in zip(steps, matches, strict=True):
        layers = []
        counts = {k: 0 for k in SYMBOLS}
        for begin, end, role in sorted(events):
            counts[role] += 1
            if role in ("router", "shortlist"):
                layers.append(
                    {
                        "products_ns": 0,
                        "activation_ns": 0,
                        "tiles": 0,
                        "product_calls": 0,
                        "fused_tiles": 0,
                        "grouped_product_calls": 0,
                    }
                )
            elif role in PRODUCTS:
                layer = layers[-1]
                layer["products_ns"] += end - begin
                layer["product_calls"] += 1
                layer["fused_tiles"] += role.endswith("gate_up")
                layer["grouped_product_calls"] += role.startswith("grouped")
            elif role == "activation":
                layers[-1]["tiles"] += 1
                layers[-1]["activation_ns"] += end - begin
        assert len(layers) == 48 and all(
            l["tiles"] > 0 and l["product_calls"] + l["fused_tiles"] == 3 * l["tiles"]
            for l in layers
        )
        native = step["counters"]
        assert sum(l["fused_tiles"] for l in layers) == native.get(
            "mapped_gate_up_tiles", 0
        )
        assert bool(sum(l["grouped_product_calls"] for l in layers)) == bool(
            native.get("routed_product_groups", 0)
        )
        assert counts["scores"] == counts["fold"] == native.get("joint_q8_layers", 0)
        out.append(
            dict(
                arm=step["arm"],
                position=step["position"],
                counts=counts,
                layers=layers,
                product_ms=sum(l["products_ns"] for l in layers) / 1e6,
                kernel_ms=step["kernel_ms"],
                exposed_h2d_ms=step["h2d_outside_kernels_ms"],
                overlap_ms=step["overlap_ms"],
                idle_ms=step["idle_ms"],
            )
        )
    return checksum.hexdigest(), out
