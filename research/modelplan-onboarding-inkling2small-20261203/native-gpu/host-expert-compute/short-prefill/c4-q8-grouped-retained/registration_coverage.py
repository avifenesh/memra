"""Price the existing calibration-ranked hot sets on pageable four-user expert misses."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent


def analyze(repo, short, output):
    sys.path.insert(0, str(short / "c4-q8-sharding"))
    from frontier import native, sha
    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    prior = json.loads((short / "c4-q8-sharding/frontier.json").read_bytes())
    registration = short / "retained-transfer/divergence/prompt-profile/wide-registration-map.json"
    plan = json.loads(registration.read_bytes())
    assert sha(fixture) == prior["input_sha256"][fixture.name] and prior["checkpoint"] == plan["checkpoint"]
    assert len(plan["calibration"]) == 8
    with np.load(fixture, allow_pickle=False) as data:
        routes = data["rows"][data["indexes"]].transpose(0, 1, 3, 2, 4).reshape(-1,63,48,32)
        prices, caps, names = data["host_bytes"], data["slots"], data["names"].tolist()
    commit = prior["commits"]["stock"]
    states, sources = native(repo, commit, routes, prices, caps, False)
    stock = prior["schedules"]["stock"]
    assert sources == stock["source_sha256"] and sha256(states.tobytes()).hexdigest() == stock["classified_routes_sha256"]
    capacity = json.loads((short / "kv-c4-k8v5/kv-serving.json").read_bytes())["arms"]["q8"]["ready"]["shared_expert_upload_bytes"]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        src = subprocess.check_output(["git", "-C", repo, "show", f"{commit}:crates/memra-engine/src/inkling2_gpu/expert_waves.rs"])
        (work / "expert_waves.rs").write_bytes(src)
        (work / "main.rs").write_bytes((HERE / "deferred_masks.rs").read_bytes())
        subprocess.run(["rustc","--edition=2024","-A","dead_code","-O",work/"main.rs","-o",work/"planner"],check=True)
        routes.astype("<u4").tofile(work/"routes")
        states.tofile(work/"states")
        prices.astype("<u4").tofile(work/"prices")
        subprocess.run([work/"planner",work/"routes",work/"states",work/"prices",str(capacity),work/"flags"],check=True)
        flags = np.fromfile(work/"flags", np.uint8).reshape(33,63,48)
    maps = {}
    for budget, entry in plan["maps"].items():
        selected = entry["selected_experts"]
        assert len(set(selected)) == len(selected) and all(0 <= k < prices.size for k in selected)
        maps[budget] = set(selected)
    cases = {}
    for i, name in enumerate(names):
        counts = dict.fromkeys(maps, 0)
        residual = []
        for j in range(33,63):
            payload, fallback = 0, 0
            for layer, (ids, classes) in enumerate(zip(routes[i,j], states[i,j], strict=True)):
                unique = dict(zip(ids.tolist(), classes.tolist(), strict=True))
                mask = flags[i,j,layer]
                for expert, cls in unique.items():
                    if cls < 2:
                        continue
                    amount = int(prices[layer, expert])
                    payload += amount
                    if (cls == 2 and mask & 2) or (cls == 3 and mask & 1):
                        continue
                    fallback += amount
                    for budget, selected in maps.items():
                        if 384 * layer + expert in selected:
                            counts[budget] += amount
            assert payload == stock["cases"][name]["late_steps"][j-33]["gpu_weight_bytes"]
            residual.append(fallback)
        cases[name] = dict(pageable_GB_per_step=sum(residual)/30e9,
                           eligible_GB_per_step={k:v/30e9 for k,v in counts.items()},
                           fraction_of_pageable={k:v/sum(residual) for k,v in counts.items()}, per_grant_bytes=residual)
    output.write_text(json.dumps(dict(checkpoint=plan["checkpoint"], fixture_sha256=sha(fixture), map_sha256=sha(registration),
        native_planner_commit=commit, planner_source_sha256=sha256(src).hexdigest(), classification_sha256=stock["classified_routes_sha256"],
        map_locked_bytes={k:v["locked_bytes"] for k,v in plan["maps"].items()}, cases=cases,
        median_pageable_GB_per_step=median(c["pageable_GB_per_step"] for c in cases.values()),
        median_eligible_fraction={k:median(c["fraction_of_pageable"][k] for c in cases.values()) for k in maps},
        scope="Existing hot expert ids were selected on eight prior calibration prompts. Native slot and wave planning replay uses 33 correlated offsets from four independently archived Q8 routes. Byte-weighted id coverage does not certify current host virtual addresses, charge or serving speed."),
        indent=2)+"\n")


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
