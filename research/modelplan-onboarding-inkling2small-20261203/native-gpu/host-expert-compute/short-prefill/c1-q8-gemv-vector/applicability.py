"""Count deployed projection launches that match each measured layer-zero operator geometry."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def check():
    base = SHORT / "c1-q8-gemv"
    fixture = read(base / "fixtures.json")
    profile = read(base / "profile.json")
    scan = SHORT.parent / "mel-native-dense-blocks/all.json"
    assert sha256(scan.read_bytes()).hexdigest() == profile["packed_scan_sha256"]
    weights = read(scan)["rows"]
    schema = fixture["suites"]
    markers = [r for r in profile["markers"] if r["arm"] == "shortlist"]
    assert len(markers) == 4
    result = {}
    for label, names in schema.items():
        records = [fixture["weights"][n]["receipt"] for n in names]
        width = records[0]["shape"][1]
        sig = tuple(r["shape"][0] for r in records)
        assert all(r["shape"][1] == width for r in records)
        signatures = defaultdict(list)
        for layer in range(48):
            keys = [r["name"].replace("layers.0.", f"layers.{layer}.") for r in records]
            if label == "attention_inputs":
                keys.extend(
                    s
                    for role in ("k", "v")
                    if (s := f"model.llm.layers.{layer}.attn.{role}_sconv.weight_proj")
                    in weights
                )
            rows = []
            for key in keys:
                size = weights[key]["raw_bytes"]
                assert size > 0 and size % (2 * width) == 0
                rows.append(size // (2 * width))
            signatures[tuple(rows)].append(layer)
        layers = signatures[sig]
        assert 0 in layers
        times = [sum(m["by_layer_ms"][label][l] for l in layers) for m in markers]
        result[label] = dict(
            input_width=width,
            operator_outputs=sig,
            matching_layers=layers,
            matching_launches_per_token=len(layers),
            all_geometry_signatures=[
                dict(outputs=k, layers=v) for k, v in signatures.items()
            ],
            matched_mean_ms=mean(times),
            total_mean_ms=profile["summary"][label]["mean_ms"],
        )
    return dict(
        checkpoint=fixture["checkpoint"],
        source_scan_sha256=profile["packed_scan_sha256"],
        trace_sha256=profile["activity_sha256"],
        suites=result,
        scope="Matches complete matrix groups and input widths in the 48-layer physical checkpoint to the layer-zero operator. Layers with extra dynamic projections remain outside the estimate. Identical shape does not establish a serving speedup.",
    )


if __name__ == "__main__":
    (HERE / "applicability.json").write_text(json.dumps(check(), indent=2) + "\n")
