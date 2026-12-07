"""Freeze physically authenticated 32-pair operator banks for the dominant marked shapes."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent.parent
sys.path.insert(0, str(SHORT / "c1-q8-adaptive-residency"))
from disk_layout import merge, signed_ranges


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def plan(live=False):
    evidence = HERE.parent / "serving-shape-coverage.json"
    charts = read(evidence)["charts"]
    layers = {}
    for bits in (3, 4):
        cost = {
            i: sum(sum(chart[i]["product_ns"].values()) for chart in charts.values())
            for i in range(48)
            if all(
                chart[i]["precision"] == bits and chart[i]["pairs_per_tile"] == [32]
                for chart in charts.values()
            )
        }
        layers[bits] = max(cost, key=cost.get)
    assert layers == {3: 17, 4: 44}
    if live:
        folder = SHORT / "c4-q8-host-packs"
        source = folder / "expert-routes.json.gz"
        cert = read(folder / "c4-host-packs.json")
        assert (
            cert["route_capture"]["archive_sha256"] == sha(source)
            and cert["route_capture"]["grants"] == 63
        )
        records = json.loads(gzip.decompress(source.read_bytes()))
        winner = read(SHORT / "c4-q8-joint-shortlist/c4-joint-shortlist.json")
        marks = [
            s
            for s in winner["activity"]["steps"]
            if s["arm"] == "joint_shortlist_decay"
        ]
        for marker in marks:
            row = records[marker["position"] - 1]
            assert (
                row["tokens"] == marker["output"]
                and row["batch"] == marker["input"]
                and row["starting_positions"] == marker["starting_positions"]
            )
        routes = np.array(
            [[ids for _, ids in sorted(r["expert_routes"])] for r in records]
        ).reshape(63, 48, 4, 8)
    else:
        source = SHORT / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
        assert (
            sha(source)
            == read(SHORT / "c4-q8-host-packs/weight-layout.json")["sources"][
                source.name
            ]
        )
        with np.load(source, allow_pickle=False) as archive:
            routes = archive["rows"][
                archive["indexes"][archive["names"].tolist().index("synchronous")]
            ].transpose(0, 2, 1, 3)
    assert routes.shape == (63, 48, 4, 8)
    ledger_file = SHORT / "c4-shard-backing/control/range-ledger.json"
    ledger = read(ledger_file)
    headers = SHORT.parent / "pure-mel-q8/pure-mel-q8-package/header-bundle"
    index = headers / "model.safetensors.index.json"
    assert (
        sha(index) == ledger["publisher_index_sha256"]
        and ledger["revision"] == read(evidence)["checkpoint"]
    )
    binding = read(index)["weight_map"]
    shards = {}
    sources = defaultdict(list)
    cases = []
    for bits, layer in layers.items():
        for position in (34, 36):
            picks = routes[position - 1, layer]
            assert (
                all(len(set(row.tolist())) == 8 for row in picks)
                and int(picks.max()) < 384
            )
            routed = picks.ravel().tolist()
            experts = list(dict.fromkeys(routed))
            fields = []
            for expert in experts:
                for role in ("w1", "w3", "w2"):
                    for field in ("trellis", "suh", "svh"):
                        key = f"model.llm.layers.{layer}.mlp.experts.{expert}.{role}.{field}"
                        file = binding[key]
                        if file not in shards:
                            raw = (headers / (file + ".metadata")).read_bytes()
                            assert (
                                sha256(raw).hexdigest()
                                == ledger["objects"][file]["metadata_sha256"]
                            )
                            start = 8 + int.from_bytes(raw[:8], "little")
                            shards[file] = start, json.loads(raw[8:start])
                        start, header = shards[file]
                        lo, hi = header[key]["data_offsets"]
                        if field == "trellis":
                            assert hi - lo == 4608 * 2304 * bits // 8
                        else:
                            k, n = (2304, 4608) if role == "w2" else (4608, 2304)
                            assert hi - lo == 2 * (k if field == "suh" else n)
                        sources[file].append((lo + start, hi + start))
                        fields.append(
                            dict(
                                expert=expert,
                                role=role,
                                field=field,
                                file=file,
                                lo=lo + start,
                                hi=hi + start,
                            )
                        )
            cases.append(
                dict(
                    layer=layer,
                    bits=bits,
                    position=position,
                    expert_ids=experts,
                    route_ids=routed,
                    descriptors=[experts.index(e) for e in routed],
                    fields=fields,
                )
            )
    objects = {}
    for name, spans in sources.items():
        oid = ledger["objects"][name]
        rows = signed_ranges(oid, merge(spans))
        objects[name] = dict(bytes=oid["bytes"], ranges=rows)
    return dict(
        checkpoint=ledger["revision"],
        shape_sha256=sha(evidence),
        route_sha256=sha(source),
        ledger_sha256=sha(ledger_file),
        route_source="captured_joint_serving"
        if live
        else "archived_synchronous_four_user_routes",
        cases=cases,
        objects=objects,
        signed_wire_bytes=sum(
            r["hi"] - r["lo"] for obj in objects.values() for r in obj["ranges"]
        ),
        source_payload_bytes=sum(
            hi - lo for s in sources.values() for lo, hi in merge(s)
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["live"]):
        raise SystemExit("expected optional live")
    result = plan(bool(sys.argv[1:]))
    (HERE / ("real-plan.json" if sys.argv[1:] else "archive-plan.json")).write_text(
        json.dumps(result, separators=(",", ":")) + "\n"
    )
    print(
        [(r["layer"], r["position"], len(r["expert_ids"])) for r in result["cases"]],
        result["signed_wire_bytes"],
    )
