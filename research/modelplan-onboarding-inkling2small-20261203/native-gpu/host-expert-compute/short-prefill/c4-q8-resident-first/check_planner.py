"""Replay the committed Rust wave planner on every layer of the archived four-user routes."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from hashlib import sha256

import numpy as np


def check(short, repo, output):
    sys.path.insert(0, str(short / "c4-q8-sharding"))
    from frontier import native, sha
    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    prior = json.loads((short / "c4-q8-sharding/frontier.json").read_bytes())
    assert sha(fixture) == prior["input_sha256"][fixture.name]
    with np.load(fixture, allow_pickle=False) as data:
        routes = data["rows"][data["indexes"]].transpose(0, 1, 3, 2, 4).reshape(-1,63,48,32)
        prices, caps = data["host_bytes"], data["slots"]
    commit = subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()
    states, sources = native(repo,commit,routes,prices,caps,False)
    classified = sha256(states.tobytes()).hexdigest()
    assert classified == prior["schedules"]["stock"]["classified_routes_sha256"]
    assert sources == prior["schedules"]["stock"]["source_sha256"]
    capacity = json.loads((short / "kv-c4-k8v5/kv-serving.json").read_bytes())["arms"]["q8"]["ready"]["shared_expert_upload_bytes"]
    harness = Path(__file__).with_suffix(".rs")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        src = subprocess.check_output(["git","-C",repo,"show",f"{commit}:crates/memra-engine/src/inkling2_gpu/expert_waves.rs"])
        (work/"expert_waves.rs").write_bytes(src)
        (work/"main.rs").write_bytes(harness.read_bytes())
        routes.astype("<u4").tofile(work/"routes")
        states.tofile(work/"states")
        prices.astype("<u4").tofile(work/"prices")
        subprocess.run(["rustc","--edition=2024","-A","dead_code","-O",work/"main.rs","-o",work/"planner"],check=True)
        raw = subprocess.check_output([work/"planner",work/"routes",work/"states",work/"prices",str(capacity)],text=True)
    n, split, ready, pending, size = map(int, raw.split())
    assert n == 33*63*48 and 0 < split < n and ready + pending == split*32
    output.write_text(json.dumps(dict(native_commit=commit, checkpoint=prior["checkpoint"], fixture_sha256=sha(fixture),
        planner_sha256=sha256(src).hexdigest(), harness_sha256=sha(harness), classifications_sha256=classified,
        layer_schedules=n, split_layers=split, ready_ranks=ready, waiting_ranks=pending, split_bytes=size,
        scope="CPU replay verifies coverage of every original rank and unchanged uploads on every unsplit layer. The 33 windows are correlated. Physical stream execution and numerical parity belong to the serving trial."),indent=2)+"\n")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
