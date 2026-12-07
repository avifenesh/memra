"""Map selected four-row rules to real checkpoint matrices in the archived RTX trace."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coverage():
    plan_path = HERE / "projection-plan.json"
    layer_path = SHORT / "small-row/native/layer-profile.json"
    census_path = SHORT / "small-row/native/coverage.json"
    router_path = SHORT / "narrow-columns/report.json"
    plan, layers, census, router_study = map(load, (plan_path, layer_path, census_path, router_path))
    assert plan["checkpoint"] == layers["checkpoint"] == census["revision"]
    assert (
        layers["activity_sha256"]
        == load(SHORT / "kv-c4-k8v5/c4-attention-attribution.json")["capture_sha256"]
    )
    methods = {(r["outputs"], r["inputs"]): r["method"] for r in plan["rules"]}
    assert len(methods) == 5 and all(r["rows"] == 4 for r in plan["rules"])
    projections = {}
    for family, matrix in layers["layers"].items():
        assert len(matrix) == 48 and sorted(row["layer"] for row in matrix) == list(range(48))
        dispatch = Counter(methods.get(tuple(row["shape"]), "default") for row in matrix)
        projections[family] = dict(
            calls=dict(dispatch), observed_c8_gpu_ms=sum(row["observed_gpu_ms"] for row in matrix)
        )
    selected = [r for r in projections.values() if "default" not in r["calls"]]
    router = next(s for s in router_study["shapes"] if s["matrix"]["shape"] == [384, 4608])
    assert router["matrix"]["revision"] == plan["checkpoint"]
    assert router["matrix"]["source_sha256"] == layers["layers"]["expert_router"][0]["source_sha256"]
    assert all(r["shape"] == [384, 4608] for r in layers["layers"]["expert_router"])
    arm = router_study["arms"].index("shared_rows")
    base = router_study["arms"].index("packed_matrix")
    router_comparison = {}
    for case in router["cases"]:
        if case["rows"] != 4:
            continue
        assert case["exact"] and case["columns"] == 384 and case["width"] == 4608
        rows = case["milliseconds"]
        router_comparison[case["cache"]] = dict(
            trials=len(rows),
            default_median_us=1000 * median(row[base] for row in rows),
            shared_rows_median_us=1000 * median(row[arm] for row in rows),
            median_paired_speedup=median(row[base] / row[arm] for row in rows),
        )
    assert router_comparison.keys() == {"warm", "evicted"}
    count = sum(sum(r["calls"].values()) for r in selected)
    assert count == 336 and projections["expert_router"]["calls"] == {"default": 48}
    return dict(
        checkpoint=plan["checkpoint"],
        gpu_activity_sha256=layers["activity_sha256"],
        inputs_sha256={p.name: digest(p) for p in (plan_path, layer_path, census_path, router_path)},
        families=projections,
        selected_calls_per_full_decode=count,
        grouped_launches_per_full_decode=48,
        traced_c8_selected_gpu_ms=sum(r["observed_c8_gpu_ms"] for r in selected),
        traced_c8_wall_ms=census["single_traced_C8_device_interval_ms"],
        next_router_rule=dict(rows=4, inputs=4608, outputs=384, method="shared_weights"),
        four_row_layer_zero_router=router_comparison,
        scope="The archived full-step timing used eight users and Q8 values. The router microbenchmark used four rows. "
        "Checkpoint shape counts predict four-user native dispatch. Actual four-user service timing requires its own run.",
    )


if __name__ == "__main__":
    (HERE / "shape-coverage.json").write_text(json.dumps(coverage(), indent=2) + "\n")
