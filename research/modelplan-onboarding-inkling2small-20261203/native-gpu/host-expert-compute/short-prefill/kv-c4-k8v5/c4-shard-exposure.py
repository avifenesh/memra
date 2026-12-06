"""Project two existing shard pairs onto the selected four-user, 77-donor run."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

repo, short, bench, output = map(Path, sys.argv[1:])
slots = short / "retained-transfer/divergence/native-visits/native-homes/backed-slots"
sys.path.insert(0, str(slots))
from profile_backing import compile_native, expert_spans, native_misses

kp = bench / "kv-precision"
base = json.loads((kp / "c4-expert-transfers.json").read_bytes())
files = [f"model-{i:05d}.safetensors" for i in (2, 3, 26)]
ranges = expert_spans(bench)
source_bytes = np.zeros((3, 48, 384), np.uint32)
for (layer, expert), spans in ranges.items():
    for name, begin, end in spans:
        if name in files:
            source_bytes[files.index(name), layer, expert] += end - begin
result = {}
fixture = kp / "c4-retention-routes.npz"
with (
    np.load(fixture, allow_pickle=False) as wire,
    tempfile.TemporaryDirectory() as folder,
):
    work = Path(folder)
    compile_native(repo, bench, work)
    costs = wire["host_bytes"]
    caps = wire["slots"]
    assert costs.shape == (48, 384) and caps.sum() == 426
    wire["slots"].tofile(work / "caps")
    costs.tofile(work / "layout")
    (source_bytes.any(axis=0) & (costs > 0)).astype("<u4").tofile(work / "mask")
    wires = wire["rows"][wire["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u4")
    for name, routes in zip(wire["names"].tolist(), wires, strict=True):
        assert (
            hashlib.sha256(routes.tobytes()).hexdigest()
            == base["offsets"][name]["selected_sha256"]
        )
        padded = np.full((63, 48, 8, 8), np.iinfo(np.uint32).max, "<u4")
        padded[:, :, :4, :] = routes
        padded.tofile(work / "trace")
        miss, total = native_misses(work, work / "trace")
        control = base["arms"]["77"]["cases"][name]
        assert (
            int(total.sum()) == control["decode_bytes"]
            and int(total[33:].sum()) == control["late_bytes"]
        )
        steps, layers, experts = miss.T
        late = steps >= 33
        bytes_by_file = (
            source_bytes[:, layers[late], experts[late]]
            .sum(axis=1)
            .astype(int)
            .tolist()
        )
        result[name] = dict(
            bytes_by_file=bytes_by_file,
            current_bytes=bytes_by_file[0] + bytes_by_file[1],
            alternative_bytes=bytes_by_file[0] + bytes_by_file[2],
            expert_upload_bytes=int(total[33:].sum()),
        )
r = np.array([(v["current_bytes"], v["alternative_bytes"]) for v in result.values()])
change = 1 - r[:, 1] / r[:, 0]
savings = (r[:, 0] - r[:, 1]) / 30
out = dict(
    checkpoint=base["checkpoint"],
    concurrency=4,
    policy_sha256=base["arms"]["77"]["policy_sha256"],
    donor_slots=77,
    source_files=files,
    control_pair=[files[0], files[1]],
    candidate_pair=[files[0], files[2]],
    fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
    route_windows=len(result),
    late_grants_per_window=30,
    cases=result,
    lower=int((change > 0).sum()),
    equal=int((change == 0).sum()),
    median_fraction=float(np.median(change)),
    median_bytes_per_grant=float(np.median(savings)),
    minimum_fraction=float(change.min()),
    maximum_fraction=float(change.max()),
    scope="Source-weight bytes addressed in file-backed shards by production expert-cache misses on archived Q8 routes. Excludes access costs, page cache residency and disk I/O. Shard pair chosen previously on independent C8 calibration.",
)
output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
print({k: v for k, v in out.items() if k not in ("cases", "scope")})
