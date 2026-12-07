"""Recover pair counts from the production descriptor and rank-map copies before each GPU tile."""

from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parents[1]
sys.path.insert(0, str(SHORT / "c4-q8-early-gate"))
from gate_trace import layer_activities, read_windows

ROLES = ("gate", "up", "down")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pair_count(copies, compute_stream):
    # The wave submits one descriptor (three four-word planes) and one u32 rank index per pair.
    descriptor, index = copies
    assert descriptor[2] == index[2] == compute_stream
    assert descriptor[1] <= index[0] and all(
        c[3] == 1 and c[5] == "memcpy" for c in copies
    )
    assert 0 < index[4] <= 128 and index[4] % 4 == 0 and descriptor[4] == 24 * index[4]
    return index[4] // 4


def recover(step, records):
    metadata = [r for r in records if r[3] == 1 and r[4] < 4096]
    starts = [r[0] for r in metadata]
    layers = []
    product_ns = 0
    calls = 0
    for layer, (ready, weights, tiles) in enumerate(
        layer_activities(records, step["counters"])
    ):
        out = []
        for tile in tiles:
            stream = tile[0][2]
            assert len({r[2] for r in tile}) == 1
            left, right = bisect_left(starts, ready), bisect_left(starts, tile[0][0])
            copies = [r for r in metadata[left:right] if r[2] == stream]
            pairs = pair_count(copies, stream)
            assert copies[-1][1] <= tile[0][0]
            elapsed = {
                role: tile[i][1] - tile[i][0]
                for role, i in zip(ROLES, (1, 4, 8), strict=True)
            }
            assert all(v > 0 for v in elapsed.values())
            out.append(dict(pairs=pairs, product_ns=elapsed))
            calls += 3
            product_ns += sum(elapsed.values())
            ready = tile[-1][1]
        assert sum(r["pairs"] for r in out) == 32
        layers.append(
            dict(
                layer=layer,
                bits=3 if layer < 40 else 4,
                expert_bytes=sum(copy[4] for copy in weights),
                tiles=out,
            )
        )
    (measured,) = [
        k
        for k in step["kernels_by_time"]
        if "selected_product<false, true>" in k["kernel"]
    ]
    assert calls == measured["calls"] and product_ns == round(
        measured["milliseconds"] * 1e6
    )
    return dict(
        position=step["position"],
        kernel_ns=round(step["kernel_ms"] * 1e6),
        product_ns=product_ns,
        calls=calls,
        layers=layers,
    )


def capture(directory, report_name, stem, proof_name, arm):
    report_path = directory / report_name
    report = read(report_path)
    proof = read(directory / proof_name)
    archive = directory / (stem + ".tsv.gz")
    assert (
        report["phase"] == "complete"
        and report["activity"]["activity_sha256"] == proof["full"]
    )
    assert digest(archive) == proof["archive_sha256"]
    steps = [s for s in report["activity"]["steps"] if s["arm"] == arm]
    assert [s["position"] for s in steps] == [34, 36]
    windows = read_windows(archive, proof["extracted"], steps)
    return dict(
        checkpoint=report["checkpoint"],
        report_sha256=digest(report_path),
        trace_sha256=proof["full"],
        archive_sha256=proof["archive_sha256"],
        arm=arm,
        steps=[recover(s, rows) for s, rows in zip(steps, windows, strict=True)],
    )


def validate_calibration():
    sys.path.insert(0, str(HERE.parent))
    from serving_shapes import run as grid_profile

    grid = grid_profile()
    history = capture(
        SHORT / "c4-q8-expert-products",
        "c4-products.json",
        "expert-windows",
        "expert-window-source.json",
        "separate",
    )
    assert history["trace_sha256"] == grid["source_activity_sha256"]
    for step in history["steps"]:
        for layer, check in zip(
            step["layers"], grid["charts"][step["position"]], strict=True
        ):
            assert [t["pairs"] for t in layer["tiles"]] == check["pairs_per_tile"]
            assert {
                role: sum(t["product_ns"][role] for t in layer["tiles"])
                for role in ROLES
            } == check["product_ns"]
    return dict(
        grid_sha256=grid["source_grid_sha256"],
        independent_checked_kernel_calls=sum(s["calls"] for s in history["steps"]),
        independent_checked_layers=96,
        matched_grid_widths_and_role_times=True,
    )


def summarize(steps):
    width_time = Counter()
    cells = Counter()
    locations = defaultdict(list)
    for s in steps:
        for layer in s["layers"]:
            for i, t in enumerate(layer["tiles"]):
                bits, w = layer["bits"], t["pairs"]
                cost = sum(t["product_ns"].values())
                key = (bits, w)
                width_time[w] += cost
                cells[key] += cost
                locations[key].append((cost, s["position"], layer["layer"], i))
    total = sum(width_time.values())
    assert total == sum(s["product_ns"] for s in steps)
    ranks = [
        dict(pairs=k, product_ms=v / 1e6, product_share_percent=100 * v / total)
        for k, v in width_time.most_common()
    ]
    # Freeze the busiest width/precision cells on these markers before any new kernel times are read.
    shortlist = []
    covered = 0
    for (bits, width), ns in cells.most_common():
        cost, mark, layer, tile = max(locations[bits, width])
        shortlist.append(
            dict(
                bits=bits,
                width=width,
                cell_product_ns=ns,
                position=mark,
                layer=layer,
                tile=tile,
                sample_product_ns=cost,
            )
        )
        covered += ns
        if 2 * covered >= total:
            break
    result = []
    for s in steps:
        selected = {(c["bits"], c["width"]) for c in shortlist}
        ns = sum(
            sum(t["product_ns"].values())
            for layer in s["layers"]
            for t in layer["tiles"]
            if (layer["bits"], t["pairs"]) in selected
        )
        result.append(
            dict(
                position=s["position"],
                selected_work_ms=ns / 1e6,
                if_twice_as_fast_saved_ms=ns / 2e6,
                kernel_only_ms_if_twice_as_fast=(s["kernel_ns"] - ns / 2) / 1e6,
            )
        )
    return dict(
        widths=ranks,
        covered_by_1_4_8_percent=100
        * sum(width_time.get(w, 0) for w in (1, 4, 8))
        / total,
        selected_cells=shortlist,
        selected_work_percent=100 * covered / total,
        conditional_time_budget=result,
    )


def profile(resident):
    calibration = validate_calibration()
    if resident:
        d = SHORT / "c4-q8-joint-resident"
        shape = capture(
            d,
            "c4-joint-resident.json",
            "expert-windows",
            "expert-window-source.json",
            "resident_first",
        )
        verified = read(d / "grouped-resident_first-verified.json")
        assert verified["archive_sha256"] == digest(
            d / "verified-input-grouped-resident_first.tar.gz"
        )
        assert (
            verified["partial_report_sha256"] == shape["report_sha256"]
            and verified["measured_quality_preserved"]
        )
    else:
        d = SHORT / "c4-q8-joint-shortlist"
        shape = capture(
            d,
            "c4-joint-shortlist.json",
            "c4-timed-windows",
            "c4-timed-windows-source.json",
            "joint_shortlist_decay",
        )
        io = read(d / "http-verification.json")
        assert (
            io["report_sha256"] == shape["report_sha256"]
            and io["quality"][shape["arm"]]["measured_quality_preserved"]
        )
    shape.update(
        calibration=calibration,
        **summarize(shape["steps"]),
        scope="Two marked short-context four-user grants. Descriptor and rank-index H2D sizes identify tile width. The kernel-only scenarios assume the stated speedup at every selected location. Each chosen site is a representative for testing. Expert IDs and repeated-ID ordering require a matched route replay.",
    )
    return shape


if __name__ == "__main__":
    earlier = profile(False)
    (HERE / "grouped-shapes.json").write_text(json.dumps(earlier, indent=2) + "\n")
    result = profile(True)
    (HERE / "winner-shapes.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        result["calibration"],
        result["selected_cells"],
        result["conditional_time_budget"],
    )
