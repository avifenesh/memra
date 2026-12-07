"""Reconstruct resident-first product launches and DMA overlap from the CUDA records."""

import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-q8-cpu-shards"))
from collect_windows import collect
from expert_windows import common_time, duration, events, merged


def verify(directory=HERE, report_name="c4-resident-first", control="pinned"):
    source = directory / (report_name + ".json")
    report = json.loads(source.read_bytes())
    if report["phase"] != "complete" or not report.get("activity"):
        return
    collect(directory, report_name, 4, 4)
    packed = (directory / "expert-windows.tsv.gz").read_bytes()
    raw = gzip.decompress(packed)
    proof = json.loads((directory / "expert-window-source.json").read_bytes())
    assert sha256(raw).hexdigest() == proof["extracted"] and sha256(packed).hexdigest() == proof["archive_sha256"]
    assert proof["full"] == report["activity"]["activity_sha256"]
    records = events(raw)
    rows = {}
    for step in report["activity"]["steps"]:
        key = step["arm"], step["position"]
        data = [r for r in records if step["start_ns"] <= r[0] < step["end_ns"]]
        assert all(r[1] <= step["end_ns"] for r in data)
        kernels = merged([(r[0], r[1]) for r in data if r[-1] != "memcpy"])
        h2d = merged([(r[0], r[1]) for r in data if r[-1] == "memcpy" and r[3] == 1])
        expert = [r for r in data if "selected_product" in r[-1]]
        size = sum(r[4] for r in data if r[-1] == "memcpy" and r[3] == 1 and r[4] >= 4096)
        idle = step["end_ns"] - step["start_ns"] - duration(merged([(r[0], r[1]) for r in data]))
        overlap = common_time(kernels, h2d)
        actual = dict(product_calls=len(expert), product_ms=sum(r[1]-r[0] for r in expert)/1e6,
                      kernel_ms=duration(kernels)/1e6, exposed_h2d_ms=(duration(h2d)-overlap)/1e6,
                      overlapping_h2d_ms=overlap/1e6, idle_ms=idle/1e6)
        priced, = [v for v in report["split_wave_activity"] if (v["arm"], v["position"]) == key]
        assert all(abs(actual[k] - priced[k]) < 1e-6 for k in actual)
        assert size == step["counters"]["expert_upload_bytes"]
        rows[key] = dict(**actual, expert_bytes=size, split_bytes=priced["split_bytes"], split_layers=priced["wave_layers"])
    pairs = []
    for pos in (34, 36):
        before, after = rows[control, pos], rows["resident_first", pos]
        assert before["expert_bytes"] == after["expert_bytes"] and before["split_layers"] == 0 < after["split_layers"]
        assert after["product_calls"] > before["product_calls"]
        pairs.append(dict(position=pos, control=before, candidate=after))
    out = dict(checkpoint=report["checkpoint"], report_sha256=sha256(source.read_bytes()).hexdigest(),
               full_trace_sha256=proof["full"], windows_sha256=proof["extracted"], pairs=pairs)
    stage = directory / "cuda-verification.pending"
    stage.write_text(json.dumps(out, indent=2) + "\n")
    stage.replace(directory / "cuda-verification.json")


if __name__ == "__main__":
    with (HERE / "verification.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        verify()
