"""Match every remaining packed BF16 launch to the actual model and four-user trace."""

from bisect import bisect_right
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plan(short, headers, packing, config):
    previous = short / "c4-q8-projections"
    serving = read(previous / "c4-cold-router.json")
    windows = read(previous / "expert-windows.json")
    proof = read(previous / "expert-window-source.json")
    archive = previous / "expert-windows.tsv.gz"
    assert serving["quality"]["six_shapes"]["measured_quality_preserved"]
    assert digest(archive) == proof["archive_sha256"]
    assert proof["full"] == windows["source_activity_sha256"] == serving["trace"]["activity"]["activity_sha256"]
    with gzip.open(archive, "rb") as f:
        stream = f.read()
    assert sha256(stream).hexdigest() == proof["extracted"] == windows["activity_sha256"]
    entries = []
    for line in stream.splitlines():
        if b"ink2g_sgemm_bf16_kernel" in line:
            start, end = map(int, line.split(b"\t", 2)[:2])
            entries.append((start, end))

    costs = []
    dynamic_layers = list(range(5, 48, 6))
    for step in serving["trace"]["activity"]["steps"]:
        if step["arm"] != "six_shapes":
            continue
        regions = next(w["layers"] for w in windows["windows"] if w["marker"] == step["marker"])
        ends = [r["last_reduction_ns"] for r in regions]
        assert len(ends) == 48 and ends == sorted(ends)
        by_layer = {}
        for start, end in entries:
            if step["start_ns"] <= start < step["end_ns"]:
                layer = bisect_right(ends, start)
                assert end <= (regions[layer]["route_ns"] if layer < 48 else step["end_ns"])
                by_layer.setdefault(layer, []).append((end - start) / 1e6)
        assert sorted(by_layer) == dynamic_layers + [48]
        assert all(len(by_layer[l]) == 2 for l in dynamic_layers) and len(by_layer[48]) == 1
        conv = sum(sum(by_layer[l]) for l in dynamic_layers)
        head = sum(by_layer[48])
        original = [r for r in step["kernels_by_time"] if "ink2g_sgemm_bf16_kernel" in r["kernel"]]
        assert len(original) == 1 and original[0]["calls"] == 17
        assert abs(original[0]["milliseconds"] - conv - head) < 1e-6
        costs.append(dict(position=step["position"], marker=step["marker"],
                          dynamic_ms=conv, head_ms=head, individual_ms=by_layer))
    assert [r["position"] for r in costs] == [34, 36]

    footprint = read(short / "device-read-bandwidth/weight-footprint.json")
    assert footprint["source_sha256"][packing.name] == digest(packing)
    assert footprint["source_sha256"][config.name] == digest(config)
    ledger = read(short / "c4-shard-backing/control/range-ledger.json")
    index_path = headers / "model.safetensors.index.json"
    assert digest(index_path) == ledger["publisher_index_sha256"]
    index = read(index_path)["weight_map"]
    keys = sorted(k for k in index if k.endswith((".k_sconv.weight_proj", ".v_sconv.weight_proj")))
    wanted = [f"model.llm.layers.{l}.attn.{axis}_sconv.weight_proj" for l in dynamic_layers for axis in ("k", "v")]
    assert set(keys) == set(wanted)
    head_key = "model.llm.unembed.weight"
    packed = read(packing)["rows"]
    metadata = {}
    for name in {index[k] for k in [*keys, head_key]}:
        path = headers / (name + ".metadata")
        assert digest(path) == ledger["objects"][name]["metadata_sha256"]
        raw = path.read_bytes()
        metadata.update(json.loads(raw[8:8 + int.from_bytes(raw[:8], "little")]))
    records = {}
    for key in [*keys, head_key]:
        field = metadata[key]
        assert field["dtype"] == "BF16" and field["shape"] == ([201024, 4608] if key == head_key else [32, 4608])
        lo, hi = field["data_offsets"]
        assert packed[key]["verified_words"] * 2 == packed[key]["raw_bytes"] == hi - lo
        records[key] = dict(stored_shape=field["shape"], packed_bytes=packed[key]["data_bytes"] + packed[key]["descriptor_bytes"])
    emitted = read(config)["text_config"]["unpadded_vocab_size"]
    assert emitted == footprint["emitted_logit_head"]["emitted_rows"] == 200058
    result = read(short / "c4-q5-fold-projections/shape-coverage.json")
    assert serving["checkpoint"] == footprint["checkpoint"] == result["checkpoint"] == ledger["revision"]
    result["residual"] = dict(control=serving["rules"]["six_shapes"], measured=costs,
        added_rules=[dict(rows=4, inputs=4608, outputs=32, method="grouped_shared_rows"),
                     dict(rows=4, inputs=4608, outputs=emitted, method="shared_weights")],
        expected_dispatch={"six": [384, 48], "seven": [400, 48], "eight": [401, 48]},
        original_fields=records, prior_serving_sha256=digest(previous / "c4-cold-router.json"),
        prior_package_sha256=serving["package_sha256"], native=serving["build"], sources=footprint["source_sha256"],
        trace_archive_sha256=proof["archive_sha256"], method_sha256=digest(Path(__file__)),
        scope="Sixteen fallback launches precede the corresponding router on the eight dynamic-convolution "
              "layers. One fallback follows the last expert reduction and computes the emitted vocabulary head.")
    return result


if __name__ == "__main__":
    short, headers, packing, config, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(plan(short, headers, packing, config), indent=2) + "\n")
