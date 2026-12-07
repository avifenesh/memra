"""Identify gate, up and down GPU product times from the authenticated serving trace."""

import hashlib
import json
from pathlib import Path
import sys


def attribute(report, path):
    receipt = report["trace"]["activity"]
    digest = hashlib.sha256()
    steps = receipt["steps"]
    selected = [[] for _ in steps]
    footer = False
    with path.open("rb") as source:
        for line in source:
            digest.update(line)
            assert not footer
            if line.startswith(b"#"):
                assert line.strip() == b"# end\tdropped=0\tmalformed=0"
                footer = True
                continue
            start, end, _, _, kind, _, *tail = line.strip().split(b"\t")
            if kind != b"0":
                continue
            symbol = tail[-1]
            roles = [tag for token, tag in ((b"ink2g_route_kernel", "route"), (b"selected_product", "product"),
                                              (b"ink2g_swiglu_kernel", "activation")) if token in symbol]
            if not roles:
                continue
            assert len(roles) == 1
            begin, finish = int(start), int(end)
            for i, step in enumerate(steps):
                if step["start_ns"] <= begin < step["end_ns"]:
                    assert begin < finish <= step["end_ns"]
                    selected[i].append((begin, finish, roles[0]))
                    break
    assert footer and receipt["activity_sha256"] == digest.hexdigest()
    out = []
    for step, events in zip(steps, selected, strict=True):
        layers = []
        pattern = ("product", "product", "activation", "product")
        names = ("gate", "up", "activation", "down")
        cursor = 0
        for begin, end, role in sorted(events):
            if role == "route":
                assert cursor == 0
                layers.append(dict(gate=0, up=0, down=0, activation=0, tiles=0))
                continue
            assert layers and pattern[cursor] == role, (step["arm"], step["position"], len(layers), cursor, role)
            layers[-1][names[cursor]] += end - begin
            cursor = (cursor + 1) % 4
            if cursor == 0:
                layers[-1]["tiles"] += 1
        assert len(layers) == 48 and cursor == 0 and all(layer["tiles"] for layer in layers)
        times = {role: sum(layer[role] for layer in layers) / 1e6 for role in names}
        tiles = sum(layer["tiles"] for layer in layers)
        product = [k for k in step["kernels_by_time"] if "selected_product<false, true>" in k["kernel"]]
        assert len(product) == 1 and product[0]["calls"] == 3 * tiles
        assert abs(times["gate"] + times["up"] + times["down"] - product[0]["milliseconds"]) < 1e-6
        out.append(dict(arm=step["arm"], position=step["position"], tiles=tiles, times_ms=times, layers_ns=layers))
    return dict(checkpoint=report["checkpoint"], package_sha256=report["package_sha256"],
                source_activity_sha256=digest.hexdigest(), steps=out)


if __name__ == "__main__":
    report, trace = map(Path, sys.argv[1:])
    print(json.dumps(attribute(json.loads(report.read_bytes()), trace), indent=2))
