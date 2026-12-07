"""Bind both timing arms to the qualified client history and price the prior kernel result."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import mean
import gzip
import json
import sys
import tarfile

from product_profile import read_windows

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() == text:
        return
    tmp = path.with_suffix(".pending")
    tmp.write_text(text)
    tmp.replace(path)


def windows(folder, name):
    source = read(folder / "expert-window-source.json")
    report = read(folder / name)
    activity = report["activity"]
    arc = folder / "expert-windows.tsv.gz"
    assert (
        sha(arc) == source["archive_sha256"]
        and source["full"] == activity["activity_sha256"]
    )
    checksum, rows = read_windows(BytesIO(gzip.decompress(arc.read_bytes())), activity)
    assert checksum == source["extracted"]
    return report, {(r["arm"], r["position"]): r for r in rows}


def plan():
    solo = SHORT / "c4-q8-expert-products"
    winner = SHORT / "c4-q8-joint-resident"
    old, old_rows = windows(solo, "c4-products.json")
    joint, new_rows = windows(winner, "c4-joint-resident.json")
    client = read(winner / "grouped-resident_first-verified.json")
    proof = read(winner / "cuda-verification.json")
    prior_profile = read(solo / "completed-profile.json")
    assert client["archive_sha256"] == sha(
        winner / "verified-input-grouped-resident_first.tar.gz"
    ) and client["partial_report_sha256"] == proof["report_sha256"] == sha(
        winner / "c4-joint-resident.json"
    )
    assert (
        client["measured_quality_preserved"]
        and client["exact_heads"] == 28
        and client["exact_uncertain_heads"] == 10
    )
    prior = read(solo / "grouped-both-verified.json")
    with tarfile.open(solo / "verified-input-grouped-both.tar.gz") as bundle:
        archived = bundle.extractfile("report.json").read()
    assert sha256(archived).hexdigest() == prior["partial_report_sha256"]
    assert json.loads(archived)["trials"]["both"] == old["trials"]["both"]
    assert (
        prior["archive_sha256"] == sha(solo / "verified-input-grouped-both.tar.gz")
        and prior["measured_quality_preserved"]
        and prior["package_sha256"] == old["package_sha256"]
    )
    keys = [
        "expert_cache_hits",
        "expert_cache_misses",
        "expert_upload_bytes",
        "expert_upload_calls",
        "pinned_retained_bytes",
        "pinned_retained_fills",
        "gathered_upload_bytes",
        "gathered_upload_waves",
        "joint_q8_layers",
        "small_bf16_projections",
        "grouped_bf16_launches",
    ]
    rounds = [
        r
        for r in joint["trials"]["resident_first"]["rounds"]
        if r["arm"] == "resident_first"
    ]
    grants = [
        [
            [s["positions"], [s["counters"].get(k, 0) for k in keys]]
            for s in r["decode_profile"]
        ]
        for r in rounds
    ]
    assert len(grants) == 2 and len(grants[0]) == 63 and grants[0] == grants[1]
    control = dict(
        checkpoint=joint["checkpoint"],
        binary_sha256=joint["build"]["binary_sha256"],
        native_commit=joint["build"]["native_commit"],
        control_policy=joint["control_policy"],
        report_sha256=proof["report_sha256"],
        archive_sha256=client["archive_sha256"],
        counter_keys=keys,
        grants=grants[0],
    )
    write(HERE / "winner-control.json", control)
    sys.path.insert(0, str(SHORT / "c4-q8-residency-frontier"))
    from resident_windows import current

    regions, steps = current()
    link = read(winner / "paired-budget.json")["registered_GB_s"]
    forecast = []
    for w, step in zip(regions, steps, strict=True):
        pos = step["position"]
        base = old_rows["separate", pos]
        fused = old_rows["both", pos]
        fresh = new_rows["resident_first", pos]
        assert all(
            x["input"] == step["input"]
            and x["output"] == step["output"]
            and x["starting_positions"] == step["starting_positions"]
            for x in old["activity"]["steps"]
            if x["position"] == pos
        )
        assert (
            fresh["counts"]["shortlist"]
            == fresh["counts"]["scores"]
            == fresh["counts"]["fold"]
            == 48
        )
        assert base["counts"]["router"] == fused["counts"]["router"] == 48
        per_layer = []
        for i, (a, b, c, region) in enumerate(
            zip(
                base["layers"],
                fused["layers"],
                fresh["layers"],
                w["layers"],
                strict=True,
            )
        ):
            assert i == region["layer"] and a["tiles"] == b["tiles"]
            cu = c["products_ns"] / 1e6
            other = region["routed_kernels_ms"] - cu
            assert other >= 0
            expected = cu * b["products_ns"] / a["products_ns"]
            transfer = region["expert_bytes"] / (link * 1e6)
            before = max(cu + other, transfer)
            per_layer.append(
                dict(
                    layer=i,
                    old_tiles=a["tiles"],
                    current_tiles=c["tiles"],
                    current_product_ms=cu,
                    old_product_gain_fraction=1 - b["products_ns"] / a["products_ns"],
                    expected_kernel_ms_saved=cu - expected,
                    expected_layer_ms_saved=before - max(other + expected, transfer),
                    best_layer_ms_saved_if_products_free=before - max(other, transfer),
                )
            )
        prior_layers = prior_profile["arms"]
        assert all(
            abs(
                row["product_ms"]
                - next(s for s in prior_layers[key] if s["position"] == pos)[
                    "product_ms"
                ]
            )
            < 1e-6
            for row, key in ((base, "separate"), (fused, "both"))
        )
        optimistic = w["optimistic_step_ms"]["registered_host_copy_replay"]
        direct = sum(r["expected_layer_ms_saved"] for r in per_layer)
        forecast.append(
            dict(
                position=pos,
                unchanged_input_output_ids=True,
                old_tiles=base["counts"]["activation"],
                new_tiles=fresh["counts"]["activation"],
                current_product_ms=fresh["product_ms"],
                expected_kernel_ms_saved=sum(
                    r["expected_kernel_ms_saved"] for r in per_layer
                ),
                expected_layer_ms_saved=direct,
                ideal_layer_local_before_ms=optimistic,
                ideal_layer_local_after_ms=optimistic - direct,
                physical_exposure_if_products_free_ms=sum(
                    r["best_layer_ms_saved_if_products_free"] for r in per_layer
                ),
                layers=per_layer,
            )
        )
    result = dict(
        checkpoint=control["checkpoint"],
        sponsor_registered_GB_s=link,
        original_quality_heads=28,
        shortlist_matched_grants=63,
        windows=forecast,
        mean_product_ms_saved=mean(w["expected_kernel_ms_saved"] for w in forecast),
        mean_exposed_ms_saved_with_ideal_local_overlap=mean(
            w["expected_layer_ms_saved"] for w in forecast
        ),
        sources={
            str(p.relative_to(SHORT)): sha(p)
            for p in [
                solo / "completed-profile.json",
                solo / "grouped-both-verified.json",
                solo / "expert-window-source.json",
                winner / "cuda-verification.json",
                winner / "grouped-resident_first-verified.json",
                winner / "paired-budget.json",
                HERE / "product_profile.py",
            ]
        },
        scope="Each archived marker has the same client inputs, outputs and positions. This sensitivity applies the older six-rule pinned separate-to-grouped/fused product time ratio independently to each of 48 layers on the eight-rule resident-first engine. Tile counts differ between engines. The exposure estimate grants perfect overlap within each layer at the measured registered link bandwidth and excludes CPU waits. The prospective same-load HTTP comparison measures real client gains.",
    )
    write(HERE / "layer-forecast.json", result)
    return result


if __name__ == "__main__":
    r = plan()
    print(
        [
            (
                x["position"],
                x["current_product_ms"],
                x["expected_kernel_ms_saved"],
                x["expected_layer_ms_saved"],
                x["physical_exposure_if_products_free_ms"],
            )
            for x in r["windows"]
        ]
    )
