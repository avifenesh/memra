"""Qualify the paired weights and select same-width ordered historical native waves."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

from bind_routes import compile_replay, inputs, replay, selected_sites, FIXTURE
from profile_shapes import HERE, digest, pair_count, read
from codebook import make_table

sys.path.insert(0, str(HERE.parent / "routed-probe"))
from plan import assemble


def qualify_table():
    expected = make_table().tobytes()
    u16 = struct.Struct("<H")
    f16 = struct.Struct("<e")

    def half(value):
        return f16.unpack(u16.pack(value))[0]

    result = bytearray()
    mul, bias = half(0x1EEE), half(0xC931)
    for state in range(65536):
        hashed = (state * 0x83DCD12D) & 0xFFFFFFFF
        decoded = half(0x6400 + sum(hashed.to_bytes(4, "little"))) * mul + bias
        result.extend(f16.pack(decoded))
    assert result == expected == (HERE / "mul1-fp16.bin").read_bytes()
    return sha256(expected).hexdigest()


def damaged_metadata():
    rows = [
        (0, 1, 13, 1, 2592, "memcpy", "pageable"),
        (2, 3, 13, 1, 108, "memcpy", "pageable"),
    ]
    assert pair_count(rows, 13) == 27
    rejected = []
    for name, i, j, val in [
        ("descriptor_length", 0, 4, 2496),
        ("index_length", 1, 4, 111),
        ("stream", 0, 2, 15),
        ("direction", 1, 3, 2),
        ("chronology", 0, 1, 5),
    ]:
        corrupt = [list(r) for r in rows]
        corrupt[i][j] = val
        try:
            pair_count(corrupt, 13)
        except AssertionError:
            rejected.append(name)
        else:
            raise AssertionError(name)
    return rejected


def qualified_cases():
    cert, prices, slots, picks, slab = inputs()
    rows = cert["grant_comparison"]
    positions = np.array([r["positions"] for r in rows])
    proof = HERE / "winner-shapes.json"
    shapes = read(proof)
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        exe = compile_replay(w)
        control, _ = replay(exe, w, prices, slots, picks, positions, slab)
        treatment, waves = replay(exe, w, prices, slots, picks, positions, slab, True)
    counters = ["expert_upload_bytes", "pinned_retained_bytes", "gathered_upload_bytes"]
    expected = np.array([[r["fixture_bytes"][k] for k in counters] for r in rows])
    assert np.array_equal(control.sum(axis=1)[:, :3], expected) and np.array_equal(
        control, treatment
    )
    assert selected_sites(shapes, waves, picks, required=False) is None
    entries = []
    chosen = []
    for cell in shapes["selected_cells"]:
        layer, pos, width = cell["layer"], cell["position"], cell["width"]
        possible = [
            (abs(g - pos), g, i)
            for (g, l), tiles in waves.items()
            if g >= 34 and l == layer
            for i, t in enumerate(tiles)
            if len(t) == width
        ]
        _, g, i = min(possible)
        rank = waves[g, layer][i]
        experts = [int(picks[g - 1, layer, j]) for j in rank]
        entries.append((cell["bits"], layer, g, experts))
        chosen.append(
            dict(
                target_position=pos,
                archive_position=g,
                layer=layer,
                tile=i,
                width=width,
                rank_positions=rank,
                ordered_experts=experts,
                unique_experts=len(set(experts)),
            )
        )
    case_plan = assemble(
        entries,
        proof,
        FIXTURE,
        "archived_synchronous_routes_replayed_in_native_resident_first_wave_order_at_matched_layer_and_width",
    )
    case_plan["route_binding"] = chosen
    protocol = dict(
        archive_sha256=digest(FIXTURE),
        shape_report_sha256=digest(proof),
        native_planner_commit="77cad59f7cc8f6d07eb4ccd37b1fa461d9ac584d",
        matched_archived_transfer_counters=int(expected.size),
        reconstructed_layers=len(waves),
        rank_ordinals_checked=len(waves) * 32,
        historical_capture_matches_all_live_waves=False,
        qualified_table_sha256=qualify_table(),
        table_entries=65536,
        rejected_metadata=damaged_metadata(),
        sites=chosen,
    )
    return case_plan, protocol


if __name__ == "__main__":
    plan, protocol = qualified_cases()
    (HERE / "pilot-plan.json").write_text(
        json.dumps(plan, separators=(",", ":")) + "\n"
    )
    (HERE / "protocol-check.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(plan["source_payload_bytes"], plan["signed_wire_bytes"])
