"""Locate the actual matrix shapes that dominate two four-user native decode grants."""

from bisect import bisect_right
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVING = HERE.parent / "c4-q8-expert-products"


def read(path):
    return json.loads(path.read_bytes())


def run():
    report = read(SERVING / "c4-products.json")
    windows = read(SERVING / "expert-windows.json")
    assert windows["source_activity_sha256"] == report["activity"]["activity_sha256"]
    source = HERE / "serving-product-shapes.tsv.gz"
    raw = gzip.decompress(source.read_bytes())
    assert sha256(raw).hexdigest() == report["product_shapes_sha256"]
    rows = raw.decode().splitlines()
    assert rows.pop() == "# end\tdropped=0\tmalformed=0"
    marks = [s for s in report["activity"]["steps"] if s["arm"] == "separate"]
    assert [s["position"] for s in marks] == [34, 36]
    windows = {w["marker"]: w for w in windows["windows"]}
    operator = read(HERE / "product-report.json")
    assert (
        operator["checkpoint"] == report["checkpoint"]
        and operator["phase"] == "complete"
    )
    covered = {
        int(k.split("_")[1].removesuffix("pairs"))
        for precision in operator["cases"].values()
        for k in precision
    }
    assert covered == {1, 4, 8}
    batches = {}
    histogram = defaultdict(lambda: [0, 0])
    for step in marks:
        layers = windows[step["marker"]]["layers"]
        starts = [l["route_ns"] for l in layers]
        assert starts == sorted(starts) and len(starts) == 48
        selected = [[] for _ in layers]
        for line in rows:
            fields = line.split("\t")
            first = int(fields[0])
            if not step["start_ns"] <= first < step["end_ns"]:
                continue
            last, nx, ny, nz, bx, by, bz, registers, shared, dynamic = map(
                int, fields[1:-1]
            )
            assert "selected_productILb0ELb1" in fields[-1] and (
                nz,
                bx,
                by,
                bz,
                registers,
                shared,
                dynamic,
            ) == (1, 256, 1, 1, 48, 6144, 0)
            layer = bisect_right(starts, first) - 1
            assert layer >= 0 and first < last <= layers[layer]["last_reduction_ns"]
            selected[layer].append((first, 16 * nx, ny, last - first))
        work = []
        for i, group in enumerate(selected):
            group.sort()
            assert group and len(group) % 3 == 0
            by_role = defaultdict(int)
            tiles = []
            for j in range(0, len(group), 3):
                chunk = group[j : j + 3]
                assert [p[1] for p in chunk] == [2304, 2304, 4608] and len(
                    {p[2] for p in chunk}
                ) == 1
                pairs = chunk[0][2]
                tiles.append(pairs)
                for role, p in zip(("gate", "up", "down"), chunk, strict=True):
                    bucket = histogram[(3 if i < 40 else 4, role, pairs)]
                    bucket[0] += 1
                    bucket[1] += p[3]
                    by_role[role] += p[3]
            assert sum(tiles) == 32
            work.append(
                dict(
                    layer=i,
                    precision=3 if i < 40 else 4,
                    pairs_per_tile=tiles,
                    product_ns=dict(by_role),
                )
            )
        expected = [
            v for v in step["kernels_by_time"] if "selected_product<" in v["kernel"]
        ]
        observed = sum(sum(l["product_ns"].values()) for l in work)
        assert (
            len(expected) == 1
            and sum(map(len, selected)) == expected[0]["calls"]
            and abs(observed / 1e6 - expected[0]["milliseconds"]) < 1e-9
        )
        batches[step["position"]] = work
    times = defaultdict(int)
    for (bits, role, width), (count, ns) in histogram.items():
        times[width] += ns
    total = sum(times.values())
    rank = sorted(times, key=times.get, reverse=True)
    return dict(
        checkpoint=report["checkpoint"],
        source_grid_sha256=report["product_shapes_sha256"],
        source_activity_sha256=report["activity"]["activity_sha256"],
        charts=batches,
        shape_cells=[
            dict(bits=bits, role=role, pairs=width, calls=count, kernel_ms=ns / 1e6)
            for (bits, role, width), (count, ns) in sorted(histogram.items())
        ],
        measured_operator_widths=sorted(covered),
        widths_by_serving_time=[
            dict(width=w, percent=100 * times[w] / total) for w in rank
        ],
        width_covered_percent=100 * sum(times[w] for w in covered) / total,
        scope="Authentic older four-user separate-product serving configuration, two matched positions. Each layer contributes 32 expert-token pairs. Width coverage alone is an optimistic measure of operator relevance: the prior standalone eight-pair probe reused four experts. The current joint winner has separate kernel durations, and its exact per-tile expert multiplicities require its route capture.",
    )


if __name__ == "__main__":
    result = run()
    (HERE / "serving-shape-coverage.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result["width_covered_percent"], result["widths_by_serving_time"][:3])
