"""Extract the solo BF16 kernel intervals and authenticate them against the complete CUPTI capture."""

from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
import sys


def intervals(root):
    report = json.loads((root / "c1-trace.json").read_bytes())
    steps = report["activity"]["steps"]
    starts = [s["start_ns"] for s in steps]
    rows = [[] for _ in steps]
    digest = sha256()
    ended = False
    with (root / report["directory"] / "activity.tsv").open("rb") as stream:
        for raw in stream:
            assert not ended
            digest.update(raw)
            if raw.startswith(b"#"):
                assert raw.rstrip() == b"# end\tdropped=0\tmalformed=0"
                ended = True
                continue
            if b"ink2g_gemv_bf16_kernel" not in raw:
                continue
            fields = raw.split(b"\t")
            begin, end = map(int, fields[:2])
            i = bisect_right(starts, begin) - 1
            if i >= 0 and end <= steps[i]["end_ns"]:
                symbol = fields[-1]
                tile = 9 if b"ILi9ELb1" in symbol else 12
                assert tile == 9 or b"ILi12ELb1" in symbol
                rows[i].append([begin, end, tile])
    assert ended and digest.hexdigest() == report["activity"]["activity_sha256"]
    for s, row in zip(steps, rows, strict=True):
        row.sort()
        assert [r[2] for r in row] == [9, 12, 9] * 48 + [9]
        actual = sum(
            k["milliseconds"]
            for k in s["kernels_by_time"]
            if "ink2g_gemv_bf16_kernel" in k["kernel"]
        )
        assert abs(actual - sum((b - a) / 1e6 for a, b, _ in row)) < 1e-6
    return dict(
        checkpoint=report["checkpoint"],
        package_sha256=report["package_sha256"],
        activity_sha256=digest.hexdigest(),
        intervals=rows,
    )


if __name__ == "__main__":
    print(json.dumps(intervals(Path(sys.argv[1]))))
