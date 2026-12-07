"""Export real four-user retained-fill group order for CPU pack preparation timing."""

from hashlib import sha256
import json
from pathlib import Path
import sys


def export(repo, short):
    sys.path.insert(0, str(short / "c4-q8-grouped-retained"))
    from registration_coverage import replay_uploads
    routes, states, sizes, names, flags, prior, _, fixture = replay_uploads(repo, short)
    verified = json.loads((short / "c4-q8-grouped-retained/retained-pack-reuse.json").read_bytes())
    cases = {}
    for name in ("synchronous", "staggered"):
        i = names.index(name)
        grants = []
        used = set()
        for ids, classes, masks in zip(routes[i], states[i], flags[i], strict=True):
            groups = []
            for layer, (tokens, owners, mask) in enumerate(zip(ids, classes, masks, strict=True)):
                if not mask & 2:
                    continue
                distinct = dict(zip(tokens.tolist(), owners.tolist(), strict=True))
                group = []
                size = 0
                for expert, owner in distinct.items():
                    if owner != 2:
                        continue
                    key = layer * 384 + expert
                    count = int(sizes[layer, expert])
                    if size + count > 64 << 20:
                        groups.append(group)
                        group, size = [], 0
                    group.append(key)
                    size += count
                    used.add(key)
                if group:
                    groups.append(group)
            grants.append(groups)
        late_bytes = sum(int(sizes.ravel()[k]) for grant in grants[33:] for group in grant for k in group)
        targets = {policy: verified["per_offset"][policy][name] for policy in ("8GiB_second_visit_lru", "16GiB_first_visit_lru")}
        assert len(grants) == 63 and all(abs(v["eligible_MB_per_grant"] * 30e6 - late_bytes) < 1 for v in targets.values())
        cases[name] = dict(grants=grants, late_bytes=late_bytes, distinct=len(used),
                           distinct_bytes=sum(int(sizes.ravel()[k]) for k in used),
                           late_expected_reuse_bytes={k: round(v["reused_MB_per_grant"] * 30e6) for k, v in targets.items()})
    return dict(checkpoint=prior["checkpoint"], fixture_sha256=sha256(fixture.read_bytes()).hexdigest(),
                sizes=sizes.ravel().tolist(), cases=cases)


if __name__ == "__main__":
    print(json.dumps(export(*map(Path, sys.argv[1:])), separators=(",", ":")))
