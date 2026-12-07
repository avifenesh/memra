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


def ideal_coverage(visits, prices, budget):
    """Upper bound on static registered bytes when routes are fully known and pages cost nothing extra."""
    left = budget
    credit = 0
    for expert in np.argsort(-visits, kind="stable"):
        count = int(visits[expert])
        if not count or not left:
            break
        portion = min(int(prices[expert]), left)
        credit += count * portion
        left -= portion
    return credit


def replay_uploads(repo, short):
    sys.path.insert(0, str(short / "c4-q8-sharding"))
    from frontier import native, sha
    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    prior = json.loads((short / "c4-q8-sharding/frontier.json").read_bytes())
    assert sha(fixture) == prior["input_sha256"][fixture.name]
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
    return routes, states, prices, names, flags, prior, src, fixture


def analyze(repo, short, output, causal_output=None):
    routes, states, prices, names, flags, prior, src, fixture = replay_uploads(repo, short)
    from frontier import sha
    stock = prior["schedules"]["stock"]
    commit = prior["commits"]["stock"]
    registration = short / "retained-transfer/divergence/prompt-profile/wide-registration-map.json"
    plan = json.loads(registration.read_bytes())
    assert prior["checkpoint"] == plan["checkpoint"] and len(plan["calibration"]) == 8
    maps = {}
    for budget, entry in plan["maps"].items():
        selected = entry["selected_experts"]
        assert len(set(selected)) == len(selected) and all(0 <= k < prices.size for k in selected)
        maps[budget] = set(selected)
    cases = {}
    fallback_steps = {}
    pooled_visits = np.zeros(prices.size, dtype=np.int64)
    capacity_upper = {}
    for i, name in enumerate(names):
        counts = dict.fromkeys(maps, 0)
        residual = []
        visits = np.zeros_like(pooled_visits)
        fallback_steps[name] = []
        for j in range(63):
            payload, fallback = 0, 0
            step_ids = []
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
                    key = 384 * layer + expert
                    step_ids.append(key)
                    if j < 33:
                        continue
                    fallback += amount
                    visits[key] += 1
                    for budget, selected in maps.items():
                        if key in selected:
                            counts[budget] += amount
            fallback_steps[name].append(step_ids)
            if j < 33:
                continue
            assert payload == stock["cases"][name]["late_steps"][j-33]["gpu_weight_bytes"]
            residual.append(fallback)
        assert int(visits @ prices.ravel().astype(np.int64)) == sum(residual)
        pooled_visits += visits
        capacity_upper[name] = {}
        for budget in maps:
            credit = ideal_coverage(visits, prices.ravel(), int(budget) << 30)
            assert counts[budget] <= credit <= sum(residual)
            capacity_upper[name][budget] = credit / sum(residual)
        cases[name] = dict(pageable_GB_per_step=sum(residual)/30e9,
                           eligible_GB_per_step={k:v/30e9 for k,v in counts.items()},
                           fraction_of_pageable={k:v/sum(residual) for k,v in counts.items()}, per_grant_bytes=residual)
    output.write_text(json.dumps(dict(checkpoint=plan["checkpoint"], fixture_sha256=sha(fixture), map_sha256=sha(registration),
        native_planner_commit=commit, planner_source_sha256=sha256(src).hexdigest(), classification_sha256=stock["classified_routes_sha256"],
        map_locked_bytes={k:v["locked_bytes"] for k,v in plan["maps"].items()}, cases=cases,
        median_pageable_GB_per_step=median(c["pageable_GB_per_step"] for c in cases.values()),
        median_eligible_fraction={k:median(c["fraction_of_pageable"][k] for c in cases.values()) for k in maps},
        ideal_static_fraction=dict(
            per_case_median={k:median(c[k] for c in capacity_upper.values()) for k in maps},
            synchronous=capacity_upper["synchronous"],
            one_shared_ranking_for_all_offsets={
                k:ideal_coverage(pooled_visits, prices.ravel(), int(k) << 30) / int(pooled_visits @ prices.ravel().astype(np.int64))
                for k in maps},
            method="Rank payload bytes by their actual number of distinct fallback transfers at steps 34–63. Allow splitting the final expert and ignore page rounding and registration cost. Per-case upper bounds can use different ranks for every complete route history. The shared rank uses all 33 offset histories. Both use knowledge of the future and are ceilings on address coverage only."),
        scope="Existing hot expert ids were selected on eight prior calibration prompts. Native slot and wave planning replay uses 33 correlated offsets from four independently archived Q8 routes. Byte-weighted id coverage does not certify current host virtual addresses, charge or serving speed."),
        indent=2)+"\n")
    if causal_output is not None:
        from causal_fallback import analyze as analyze_causal, retained_only_opportunity
        measured = HERE / "pageable-fallback.json"
        pinned = short / "c4-q8-pinned-retained/c4-transfer.json"
        profile = json.loads(measured.read_bytes())
        baseline = json.loads(pinned.read_bytes())
        assert profile["package_sha256"] == baseline["package_sha256"]
        assert profile["checkpoint"] == baseline["checkpoint"] == plan["checkpoint"]
        causal = analyze_causal(fallback_steps, prices.ravel(), profile, baseline)
        opportunity = retained_only_opportunity(routes, states, flags, prices, names)
        assert opportunity.pop("per_grant_total") == {name:row["per_grant_bytes"] for name,row in cases.items()}
        causal["retained_only_split"] = opportunity
        causal.update(checkpoint=plan["checkpoint"], inputs_sha256={p.name:sha(p) for p in (fixture, output, measured, pinned)},
                      method_sha256={p:sha(HERE/p) for p in ("causal_fallback.py","registration_coverage.py","deferred_masks.rs")})
        causal_output.write_text(json.dumps(causal, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
