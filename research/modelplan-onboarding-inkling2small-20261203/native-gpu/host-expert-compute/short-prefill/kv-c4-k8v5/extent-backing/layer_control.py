"""Separate the value of choosing late layers from choosing individual cold experts."""

import argparse
from collections import Counter
import importlib.util
from pathlib import Path
import tempfile

import numpy as np

from study import inputs, read, save, sha
from whole_experts import stages


def run(c4, backing, geometry, policy_file, repo, output):
    files, runs, costs, placement, spec, prompts = inputs(c4, backing, geometry)
    policy = read(policy_file)
    assert policy["geometry_sha256"] == sha(geometry)
    chosen = np.array(policy["disk_backed_experts"])
    counts_by_layer = Counter(chosen[:, 0])
    fixture = c4 / "cache-retention/c4-retention-routes.npz"
    with np.load(fixture, allow_pickle=False) as f:
        routes, slots = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4), f["slots"]
    ref = read(c4 / "c4-expert-transfers.json")
    loader = importlib.util.spec_from_file_location("native_backing_replay", c4 / "fixed-residency/study.py")
    native = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(native)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        native.compile_replay(repo, ref, work)
        full, _ = native.replay(work, routes, costs, slots)
        late = np.fromfile(work / "late", dtype="u1").reshape(full.shape)
    joint = np.concatenate([prompts[i] for i in spec["c4_slots"]])
    seen = np.zeros(costs.shape, dtype=bool)
    for layer in range(48):
        seen[layer, joint[:, layer].ravel()] = True
    def price(selected):
        l, e = selected.T
        return {"prompt_bytes": int((seen[l, e]*costs[l, e]).sum()),
                "full": (full[:, l, e]*costs[l, e]).sum(axis=1),
                "late": (late[:, l, e]*costs[l, e]).sum(axis=1)}
    fitted = price(chosen)
    previous = read(policy_file.with_name("whole-heldout.json"))["arms"]
    assert fitted["prompt_bytes"] == previous["extent"]["prompt_bytes"]
    for k in ("full", "late"):
        np.testing.assert_array_equal(fitted[k], previous["extent"][k])
    controls = []
    for seed in range(32):
        rng = np.random.default_rng(seed)
        pairs = np.array([(l,e) for l,n in sorted(counts_by_layer.items())
                          for e in rng.choice(np.flatnonzero(costs[l]), n, replace=False)])
        host, boot, payload = stages(placement, files, runs, pairs)
        assert max(host, boot) <= policy["original_candidate_host_pages_bytes"]
        assert payload == policy["overlay_expert_payload_bytes"]
        values = price(pairs)
        summary = dict(seed=seed, host_pages_bytes=host, boot_pages_bytes=boot,
                       prompt_bytes=values["prompt_bytes"])
        for key in ("full", "late"):
            summary[key+"_bytes"] = values[key].tolist()
            summary["median_"+key+"_reduction_from_shards"] = float(np.median(1 - values[key]/previous["armed"][key]))
            summary["median_"+key+"_reduction_from_picking_ids"] = float(np.median(1 - fitted[key]/values[key]))
        controls.append(summary)
    quantities = ("prompt_bytes", "median_late_reduction_from_shards", "median_late_reduction_from_picking_ids",
                  "median_full_reduction_from_shards", "median_full_reduction_from_picking_ids")
    stats = {key: {label:float(val) for label,val in zip(("min","median","max"),
                             np.quantile([row[key] for row in controls], [0, .5, 1]), strict=True)} for key in quantities}
    save(output, dict(checkpoint=policy["checkpoint"], policy_sha256=sha(policy_file), fixture_sha256=sha(fixture),
                      layers={int(k):int(v) for k,v in sorted(counts_by_layer.items())}, controls=controls, statistics=stats,
                      scope="32 predetermined uniform random subsets of the host experts, holding each chosen layer's count and total payload constant. All layouts meet the same compulsory RAM budget. Held-out estimates are modeled file-backed source bytes."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("c4","backing","geometry","policy_file","repo","output"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
