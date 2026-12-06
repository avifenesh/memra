"""Price a fixed host disk/RAM extent map against whole-shard backing on Inkling."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

PAGE = 4096
BLOCK = 64 << 20
FIELD = re.compile(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(\d+)\.w[123]\.(?:trellis|suh|svh)")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, result):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def merge(ranges):
    spans = []
    for lo, hi in sorted(ranges, key=lambda span: (span[0], span[1])):
        assert lo < hi
        if spans and lo <= spans[-1][1]:
            spans[-1][1] = max(hi, spans[-1][1])
        else:
            spans.append([lo, hi])
    return spans


def compact_headers(headers, receipt, output):
    registry = read(receipt)["headers_sha256"]
    files = sorted(registry)
    fields = defaultdict(list)
    for f, name in enumerate(files):
        content = (headers / (name + ".metadata")).read_bytes()
        size = int.from_bytes(content[:8], "little")
        raw = content[8:8 + size]
        assert len(raw) == size and hashlib.sha256(raw).hexdigest() == registry[name]
        for field, meta in json.loads(raw).items():
            match = FIELD.fullmatch(field)
            if match:
                layer, expert = map(int, match.groups())
                lo, hi = meta["data_offsets"]
                fields[layer, expert].append((f, 8 + size + lo, 8 + size + hi))
    runs = np.empty((48, 384, 2, 3), dtype="<i8")
    for layer in range(48):
        for expert in range(384):
            rows = fields[layer, expert]
            assert len(rows) == 9
            parts = []
            for f in sorted({r[0] for r in rows}):
                parts.extend([[f, lo, hi] for lo, hi in merge((a, b) for k, a, b in rows if k == f)])
            assert len(parts) == 2 and sum(b - a for _, a, b in parts) == sum(b - a for _, a, b in rows)
            runs[layer, expert] = parts
    np.savez_compressed(output, files=np.array(files), runs=runs, header_sha=np.array([registry[f] for f in files]))


def inputs(c4, backing, geometry):
    fixture = c4 / "cache-retention/c4-retention-routes.npz"
    with np.load(fixture, allow_pickle=False) as f:
        costs = f["host_bytes"]
    with np.load(geometry, allow_pickle=False) as g:
        files, runs = g["files"].tolist(), g["runs"]
    placement = read(backing / "candidate/placement.json")
    plan = read(c4 / "c4-expert-transfers.json")
    assert placement["revision"] == plan["checkpoint"] and len(files) == 29
    sizes = (runs[..., 2] - runs[..., 1]).sum(axis=2)
    for layer, fixed in enumerate(placement["device_resident_ids"]):
        sizes[layer, fixed] = 0
    np.testing.assert_array_equal(sizes, costs)
    spec = json.loads(gzip.decompress((c4 / "prompt-grants/schedules.json.gz").read_bytes()))
    prompt = c4 / "prompt-grants/prompt-routes.txt"
    assert sha(prompt) == spec["source_sha256"][prompt.name]
    rows = np.loadtxt(prompt, dtype="<u2").reshape(-1, 48, 8)
    prompts = np.split(rows, np.cumsum(spec["lengths"])[:-1])
    assert [len(p) for p in prompts] == spec["lengths"]
    assert [spec["cases"][i] for i in spec["c4_slots"]] == plan["cohort"]
    return files, runs, costs, placement, spec, prompts


def fit(c4, backing, geometry, output):
    files, runs, costs, placement, spec, prompts = inputs(c4, backing, geometry)
    train = [i for i in range(len(prompts)) if i not in spec["c4_slots"]]
    assert len(train) == len(spec["c4_slots"]) == 4
    freq = np.zeros((48, 384))
    for i in train:
        for layer in range(48):
            freq[layer] += np.bincount(prompts[i][:, layer].ravel(), minlength=384) / len(prompts[i])
    pages = defaultdict(list)
    protected = set()
    for shard in placement["shards"]:
        f = files.index(shard["file"])
        metadata = shard["header_and_marker_ranges"]
        for lo, hi in metadata:
            protected.update((f, k) for k in range(lo // BLOCK, (hi - 1) // BLOCK + 1))
        spans = merge((lo // PAGE * PAGE, ((hi + PAGE - 1) // PAGE) * PAGE)
                      for lo, hi in metadata + shard["host_ranges"])
        assert sum(hi - lo for lo, hi in spans) == shard["host_tmpfs_page_bytes"]
        for lo, hi in spans:
            for k in range(lo // BLOCK, (hi - 1) // BLOCK + 1):
                pages[f, k].append([max(lo, k * BLOCK), min(hi, (k + 1) * BLOCK)])
    totals = {key: sum(b - a for a, b in val) for key, val in pages.items()}
    worth = defaultdict(float)
    for layer, expert in zip(*np.nonzero(costs)):
        for file, lo, hi in runs[layer, expert]:
            f, lo, hi = int(file), int(lo), int(hi)
            for k in range(lo // BLOCK, (hi - 1) // BLOCK + 1):
                overlap = min(hi, (k + 1) * BLOCK) - max(lo, k * BLOCK)
                worth[f, k] += overlap * freq[layer, expert]
    full = sum(totals.values())
    reference = read(backing / "candidate/file-home-check.json")["full_model_expected_tmpfs_bytes"]
    assert full == placement["retained_tmpfs_pages"]["host"]
    target = full - reference["host"]
    remaining = target
    selected = defaultdict(list)
    for f, k in sorted(pages.keys() - protected, key=lambda key: (worth[key] / totals[key], key)):
        need = min(remaining, totals[f, k])
        for a, b in pages[f, k]:
            stop = a + min(b - a, need)
            need -= stop - a
            if not need:
                break
        assert need == 0 and stop % PAGE == 0
        selected[f].append([k * BLOCK, stop])
        remaining -= min(remaining, totals[f, k])
        if not remaining:
            break
    assert remaining == 0
    extents = {files[f]: merge(v) for f, v in sorted(selected.items())}
    # Recompute page coverage from the sealed intervals, independent of the ranked-block loop.
    covered = sum(max(0, min(hi, b) - max(lo, a)) for (f, _), spans in pages.items()
                  for lo, hi in extents.get(files[f], []) for a, b in spans)
    assert covered == target
    save(output, dict(checkpoint=placement["revision"], geometry_sha256=sha(geometry),
                      prompt_routes_sha256=spec["source_sha256"]["prompt-routes.txt"],
                      training_prompts=[spec["cases"][i] for i in train],
                      evaluation_prompts=[spec["cases"][i] for i in spec["c4_slots"]],
                      page_bytes=PAGE, block_bytes=BLOCK, model_host_pages_bytes=full,
                      disk_backed_host_pages_bytes=covered, ram_backed_host_pages_bytes=full - covered,
                      device_preload_reference=reference["device"], extents=extents,
                      scope="Fixed host-weight backing proposal. Fit equal-weight prompt expert frequencies on the four disjoint pure-Mel prompts. Exclude blocks containing model metadata. The device preload uses the existing 2+26 backing."))


def backed_costs(files, runs, costs, extents):
    amounts = np.zeros(costs.shape, dtype="<u4")
    for l, e in zip(*np.nonzero(costs)):
        for file, lo, hi in runs[l, e]:
            for a, b in extents.get(files[file], []):
                amounts[l, e] += max(0, min(int(hi), b) - max(int(lo), a))
    assert np.all(amounts <= costs)
    return amounts


def evaluate(c4, backing, geometry, policy, repo, output):
    files, runs, costs, placement, spec, prompts = inputs(c4, backing, geometry)
    sealed = read(policy)
    assert sealed["geometry_sha256"] == sha(geometry) and sealed["checkpoint"] == placement["revision"]
    sys.path.insert(0, str(c4 / "fixed-residency"))
    # Load by absolute path because this file and the archived native replay helper share a filename.
    import importlib.util
    helper = importlib.util.spec_from_file_location("fixed_expert_replay", c4 / "fixed-residency/study.py")
    native = importlib.util.module_from_spec(helper)
    helper.loader.exec_module(native)
    fixture = c4 / "cache-retention/c4-retention-routes.npz"
    with np.load(fixture, allow_pickle=False) as f:
        names = f["names"].tolist()
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4)
        slots = f["slots"]
    ref = read(c4 / "c4-expert-transfers.json")
    previous = read(c4 / "fixed-residency/file-heldout.json")
    assert sha(fixture) == previous["fixture_sha256"] and names == previous["windows"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        native.compile_replay(repo, ref, folder)
        counts, transfers = native.replay(folder, routes, costs, slots)
        late = np.fromfile(folder / "late", dtype="u1").reshape(counts.shape)
    joint = np.concatenate([prompts[i] for i in spec["c4_slots"]])
    seen = np.zeros_like(costs, dtype=bool)
    for l in range(48):
        seen[l, joint[:, l].ravel()] = True
    assert int(costs[seen].sum()) == ref["arms"]["77"]["prompt_bytes"]
    np.testing.assert_array_equal(transfers[:, 33:, 0].sum(axis=1), (late * costs).sum(axis=(1, 2)))
    arms = {}
    for label in ("control", "armed", "extent"):
        if label == "extent" and "disk_backed_experts" in sealed:
            mask = np.zeros_like(costs, dtype=bool)
            for layer, expert in sealed["disk_backed_experts"]:
                mask[layer, expert] = True
            weights = np.where(mask, costs, 0)
            assert int(weights.sum()) == sealed["overlay_expert_payload_bytes"]
        else:
            extents = (sealed["extents"] if label == "extent" else
                       {n: [[0, 1 << 40]] for n in previous["arms"][label]["files"]})
            weights = backed_costs(files, runs, costs, extents)
        arms[label] = dict(prompt_bytes=int(weights[seen].sum()),
                           full=(counts * weights).sum(axis=(1, 2)).tolist(),
                           late=(late * weights).sum(axis=(1, 2)).tolist())
        if label != "extent":
            for key, data in arms[label].items():
                assert data == previous["arms"][label][key]
    ratios = {}
    for label in ("control", "armed"):
        ratios[label] = {}
        for key in ("prompt_bytes", "full", "late", "prompt_and_full"):
            def values(arm):
                if key == "prompt_and_full":
                    return np.array(arms[arm]["full"]) + arms[arm]["prompt_bytes"]
                return np.atleast_1d(arms[arm][key])
            a, b = values(label), values("extent")
            ratios[label][key] = dict(median_reduction=float(np.median(1-b/a)), lower=int(np.sum(b<a)),
                                      compared=len(a), median_saved_bytes=float(np.median(a-b)))
    save(output, dict(policy_sha256=sha(policy), fixture_sha256=sha(fixture), windows=names, arms=arms,
                      comparisons=ratios, scope="Source bytes addressed in disk-backed extents by native expert-cache misses on frozen Q8 routes. The 33 decode windows overlap. These counts exclude physical I/O, mapping overhead and wall time."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, args in (("headers", ("headers", "receipt", "output")),
                       ("fit", ("c4", "backing", "geometry", "output")),
                       ("eval", ("c4", "backing", "geometry", "policy", "repo", "output"))):
        group = modes.add_parser(mode)
        for name in args:
            group.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    {"headers": compact_headers, "fit": fit, "eval": evaluate}[mode](**args)
