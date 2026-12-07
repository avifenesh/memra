"""Validate the complete per-layer link demand around both measured CPU assignments."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from assign import native, ROW_BYTES, sha


def main(short, repo, output):
    lane = short/"c4-q8-cpu-shards"
    plan = json.loads((lane/"assignments.json").read_bytes())
    ref = json.loads((short/"c4-q8-sharding/frontier.json").read_bytes())
    fixture = short/"kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    assert sha(fixture) == plan["input_sha256"][fixture.name]
    with np.load(fixture,allow_pickle=False) as f:
        routes = f["rows"][f["indexes"]].transpose(0,1,3,2,4).reshape(-1,63,48,32)
        sizes, caps, i = f["host_bytes"],f["slots"],f["names"].tolist().index("synchronous")
    states,_ = native(repo,plan["commit"],routes,sizes,caps,True)
    assert sha256(states.tobytes()).hexdigest() == ref["schedules"]["decayed"]["classified_routes_sha256"]
    cases = {}
    for name,pos in plan["cases"].items():
        step = next(s for s in plan["steps"] if s["position"] == pos)
        layers = []
        for layer,(picks,classes) in enumerate(zip(routes[i,pos-1],states[i,pos-1],strict=True)):
            missing = np.unique(picks[classes >= 2])
            available = set(map(int,picks[classes == 3]))
            owned = [e for e in step["experts"] if e["layer"] == layer]
            assert {e["expert"] for e in owned} <= available
            for e in owned:
                assert e["slots"] == np.flatnonzero(picks == e["expert"]).tolist() and e["bytes"] == sizes[layer,e["expert"]]
            weights = int(sizes[layer,missing].sum())
            removed = sum(e["bytes"] for e in owned)
            output_bytes = sum(len(e["slots"])*ROW_BYTES for e in owned)
            layers.append(dict(layer=layer,gpu_control_bytes=weights,gpu_remaining_weight_bytes=weights-removed,
                cpu_result_bytes=output_bytes, input_rows=len({r//8 for e in owned for r in e["slots"]})))
        assert sum(r["gpu_control_bytes"] for r in layers) == step["gpu_weight_bytes"]
        assert sum(r["gpu_remaining_weight_bytes"]+r["cpu_result_bytes"] for r in layers) == step["remaining_H2D_bytes"]
        assert sum(r["input_rows"] for r in layers) == step["input_rows_to_download"]
        cases[name] = layers
    output.write_text(json.dumps(dict(checkpoint=plan["checkpoint"],assignments_sha256=sha(lane/"assignments.json"),
         registered_GB_s=plan["registered_copy_GB_s"],cases=cases),indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
