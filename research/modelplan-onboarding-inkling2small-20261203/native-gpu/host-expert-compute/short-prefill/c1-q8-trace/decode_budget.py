"""Resolve the solo BF16 timeline and the compute and transfer budgets for 40 tok/s."""

from bisect import bisect_right
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def run():
    sources = {}

    def read(path):
        blob = path.read_bytes()
        sources[path.name] = sha256(blob).hexdigest()
        return json.loads(blob)

    receipt = read(HERE / "c1-trace.json")
    windows = read(HERE / "expert-windows.json")
    raw = read(HERE / "expert-window-source.json")
    assert receipt["phase"] == "complete" and receipt["package_sha256"] == read(HERE / "job.json")["package_sha256"]
    assert receipt["activity"]["activity_sha256"] == raw["full"] == windows["source_activity_sha256"]
    archive = (HERE / "expert-windows.tsv.gz").read_bytes()
    stream = gzip.decompress(archive)
    assert sha256(archive).hexdigest() == raw["archive_sha256"]
    assert sha256(stream).hexdigest() == raw["extracted"] == windows["activity_sha256"]
    limits = read(HERE.parent / "c4-q8-scaling/measured-limits.json")
    assert limits["checkpoint"] == receipt["checkpoint"]
    headers = read(HERE.parent / "decode-transfer/live-header-layout.json")
    assert headers["checkpoint"] == receipt["checkpoint"] and headers["contiguous_source_runs"] == {"2": 48 * 384}
    rate = limits["rates_GB_s"]["registered_host_copy_replay"]
    gemvs = []
    for line in stream.splitlines():
        if b"ink2g_gemv_bf16_kernel" in line:
            fields = line.split(b"\t")
            tile = 9 if b"ILi9ELb1" in fields[-1] else 12
            assert tile == 9 or b"ILi12ELb1" in fields[-1]
            gemvs.append((int(fields[0]), int(fields[1]), tile))
    rows = []
    for step, region in zip(receipt["activity"]["steps"], windows["windows"], strict=True):
        assert all(step[k] == region[k] for k in ("marker", "case", "position"))
        assert not step["differing_reference_counters"]
        by_layer = [[] for _ in range(49)]
        ends = [layer["last_reduction_ns"] for layer in region["layers"]]
        assert len(ends) == 48 and ends == sorted(ends)
        for start, end, tile in gemvs:
            if step["start_ns"] <= start < step["end_ns"]:
                layer = bisect_right(ends, start)
                assert end <= (region["layers"][layer]["route_ns"] if layer < 48 else step["end_ns"])
                by_layer[layer].append((tile, (end - start) / 1e6))
        assert all([tile for tile, ms in group] == [9, 12, 9] for group in by_layer[:48])
        assert [tile for tile, ms in by_layer[48]] == [9]
        measured = {name: sum(g[i][1] for g in by_layer[:48]) for i, name in enumerate((
            "grouped_attention_inputs_ms", "attention_output_ms", "expert_router_projection_ms"))}
        measured["vocab_head_ms"] = by_layer[48][0][1]
        gemv_ms = sum(s["milliseconds"] for s in step["kernels_by_time"] if "ink2g_gemv_bf16_kernel" in s["kernel"])
        assert abs(sum(measured.values()) - gemv_ms) < 1e-6
        [copy] = step["h2d_by_stream_and_source"]
        assert copy["source"] == "pageable" and copy["with_kernels_ms"] == step["overlap_ms"] == 0
        assert copy["bytes"] == step["h2d_bytes"] and copy["calls"] == step["h2d_calls"]
        assert copy["bytes"] >= step["counters"]["expert_upload_bytes"] > 0
        misses = step["counters"]["expert_cache_misses"]
        expert_calls = step["counters"]["expert_upload_calls"]
        other_calls = copy["calls"] - expert_calls
        assert expert_calls == 9 * misses and other_calls == 49
        rows.append(dict(case=step["case"], position=step["position"], wall_ms=step["wall_ms"],
            kernel_ms=step["kernel_ms"], h2d_ms=step["h2d_ms"], kernel_copy_overlap_ms=step["overlap_ms"],
            idle_ms=step["idle_ms"], h2d_calls=copy["calls"], h2d_bytes=copy["bytes"],
            expert_misses=misses,expert_upload_calls=expert_calls,other_h2d_calls=other_calls,
            h2d_calls_at_two_source_runs_per_miss=2*misses+other_calls,
            h2d_active_GB_s=copy["bytes"]/(1e6*copy["active_ms"]), expert_window_ms=region["expert_intervals_ms"],
            other_intervals_ms=region["remaining_intervals_ms"], gemv=measured,
            minimum_kernel_ms_to_remove_for_40=max(0.,step["kernel_ms"]-25),
            h2d_ms_at_registered_copy_rate=copy["bytes"]/(1e6*rate)))
    assert len(rows) == 8 and len({s["case"] for s in rows}) == 4
    return dict(checkpoint=receipt["checkpoint"], gpu=receipt["gpu"], source_sha256=sources,
        method_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), steps=rows,
        unchanged_kernel_only_tok_s=1000/mean(s["kernel_ms"] for s in rows),
        ideal_overlap_unchanged_kernel_copy_tok_s=1000/mean(max(s["kernel_ms"],s["h2d_ms"]) for s in rows),
        registered_copy_GB_s=rate, scope="Eight marked greedy continuation steps with matched original expert counters. "
        "Active-kernel ceilings price the observed serial kernels, allowing all independent host work to overlap. "
        "Eight sampled positions do not estimate sustained HTTP throughput. BF16 launches are attributed by native "
        "layer order and the matching template geometry. The registered copy rate is a separate sponsor measurement. "
        "The call-count scenario uses the publisher's two physical source runs per expert with unchanged cache misses. "
        "The actual active backing, driver duration and serving speed require a matched transfer trial.")


if __name__ == "__main__":
    (HERE / "decode-budget.json").write_text(json.dumps(run(), indent=2) + "\n")
