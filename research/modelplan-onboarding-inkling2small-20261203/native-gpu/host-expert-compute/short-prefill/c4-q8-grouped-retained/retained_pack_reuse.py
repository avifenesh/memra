"""Replay reuse of whole immutable host packs on the deferred retained-fills path."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys

from causal_fallback import check, simulate
from registration_coverage import replay_uploads


def compute(repo, short):
    check()
    routes, states, prices, names, flags, prior, _, fixture = replay_uploads(repo, short)
    path = short / "c4-q8-grouped-retained/c4-grouped-retained.json"
    report = json.loads(path.read_bytes())
    assert report["checkpoint"] == prior["checkpoint"] and report["quality"]["joint"]["measured_quality_preserved"]
    prepare_ns_per_byte = []
    for row in report["trials"]["joint"]["rounds"]:
        if row["arm"] == "joint":
            counts = [r["counters"] for r in row["decode_profile"][-30:]]
            prepare_ns_per_byte.append(sum(c["pinned_retained_prepare_ns"] for c in counts) / sum(c["pinned_retained_bytes"] for c in counts))
    assert len(prepare_ns_per_byte) == 2
    estimates = {}
    for i, name in enumerate(names):
        grants = []
        for ids, classes, masks in zip(routes[i], states[i], flags[i], strict=True):
            grant = []
            for layer, (tokens, owners, mask) in enumerate(zip(ids, classes, masks, strict=True)):
                if mask & 2:
                    distinct = dict(zip(tokens.tolist(), owners.tolist(), strict=True))
                    grant.extend(384 * layer + expert for expert, owner in distinct.items() if owner == 2)
            grants.append(grant)
        assert len(grants) == 63
        flat = prices.ravel()
        payload = sum(int(flat[e]) for grant in grants[33:] for e in grant)
        for gib in (1, 4, 8, 16):
            for policy in ("first_visit_lru", "second_visit_lru", "fixed_prefix"):
                rows, peak = simulate(grants, flat, gib << 30, policy)
                assert sum(sum(r[:3]) for r in rows[33:]) == payload and peak <= gib << 30
                hits = sum(r[1] for r in rows[33:])
                estimates.setdefault(f"{gib}GiB_{policy}", {})[name] = dict(
                    eligible_MB_per_grant=payload / 30e6, reused_MB_per_grant=hits / 30e6,
                    hit_fraction=hits / payload, nominal_pack_ms_avoided=hits / 30e6 * mean(prepare_ns_per_byte),
                )
    summary = {key: {metric: median(v[metric] for v in cases.values()) for metric in cases["synchronous"]}
               for key, cases in estimates.items()}
    return dict(checkpoint=report["checkpoint"], fixture_sha256=sha256(fixture.read_bytes()).hexdigest(),
                report_sha256=sha256(path.read_bytes()).hexdigest(), classified_routes_sha256=prior["schedules"]["stock"]["classified_routes_sha256"],
                prepare_ns_per_byte=prepare_ns_per_byte, offsets=len(names), median_over_offsets=summary, per_offset=estimates,
                scope="CPU replay on 33 offsets of four archived prompts with initially empty device slots and bounded host packs. "
                      "Credit only repeated packs of an expert that enters a deferred retained slot, with one original payload transfer per expert. "
                      "New packs cost the baseline preparation. Nominal saved preparation scales with reused bytes. "
                      "Allocation, buffer retirement, CPU dispatch, changes in grouped-pack efficiency and actual GPU overlap need serving measurements.")


if __name__ == "__main__":
    print(json.dumps(compute(*map(Path, sys.argv[1:])), indent=2))
