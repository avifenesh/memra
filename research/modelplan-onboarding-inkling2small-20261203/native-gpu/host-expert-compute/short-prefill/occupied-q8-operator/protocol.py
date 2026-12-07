"""Bind occupied Q8 operator geometries to the existing four-session admission."""


def cases(context, rings):
    caps = context["slot_caps"]
    assert caps == [262144, 820, 820, 820]
    window = 1024
    primary_ring = rings // (40 * context["KV_key_and_value_bytes_per_layer_position"])
    assert primary_ring == 1151
    out = [("captured-and-wrapped", [(1023, 1024, 0), (1370, 1151, 1024)], False)]
    for users in (1, 4):
        for end in (256, 131072, 262144):
            geometry = context["contexts"][f"c{users}_{end}"]
            occupied = geometry["occupied_positions"]
            for sliding in (False, True):
                if sliding and end == 131072:
                    continue  # The same resident ring lengths are measured at full capacity.
                dims = []
                for length, cap in zip(occupied, caps[:users], strict=True):
                    physical = min(cap, primary_ring) if sliding else cap
                    dims.append(
                        (length - 1, physical, min(physical, window) if sliding else 0)
                    )
                words = (
                    sum(min(pos + 1, w) if w else pos + 1 for pos, _, w in dims) * 48
                )
                size = geometry[
                    "window_layer_score_bytes" if sliding else "full_layer_score_bytes"
                ]
                assert words * 8 == size
                out.append(
                    (
                        f"c{users}-{end}-" + ("window" if sliding else "full"),
                        dims,
                        sliding,
                    )
                )
    return out


def validation(context, rings):
    all_cases = cases(context, rings)
    limit = context["score_workspace_bytes"]
    above = []
    for name, dims, _ in all_cases:
        words = sum((min(pos + 1, w) if w else pos + 1) * 48 for pos, _, w in dims)
        if words * 8 > limit:
            above.append((name, words * 8 - limit))
    assert above == [("c4-262144-full", 944640)] and len(all_cases) == 11
    return {
        "cases": len(all_cases),
        "above_current_workspace": above,
        "serial_calibration_score_words": 49152,
    }
