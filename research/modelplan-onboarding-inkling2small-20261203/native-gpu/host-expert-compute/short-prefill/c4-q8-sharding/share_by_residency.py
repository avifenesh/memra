"""Locate cross-client expert reuse before measuring its impact on real serving."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from frontier import native, sha


def count_window(picks, states, prices):
    # A repeated expert ID in a layer and grant comes from a different user.
    by_user = np.sort(picks.reshape(30, 48, 4, 8), axis=-1)
    assert np.all(np.diff(by_user, axis=-1) != 0)
    order = np.argsort(picks, axis=-1, kind="stable")
    ids = np.take_along_axis(picks, order, -1)
    classes = np.take_along_axis(states, order, -1)
    duplicate = np.zeros(ids.shape, dtype=bool)
    duplicate[..., 1:] = ids[..., 1:] == ids[..., :-1]
    assert np.all(classes[..., 1:][duplicate[..., 1:]] == classes[..., :-1][duplicate[..., 1:]])
    sizes = prices[np.arange(48)[None, :, None], ids]
    assert np.array_equal(sizes == 0, classes == 0)
    result = {}
    for code, name in enumerate(("fixed_gpu", "retained_hit", "retained_fill", "bypass")):
        selected = classes == code
        repeated = duplicate & selected
        first = (~duplicate) & selected
        result[name] = dict(rank_uses=int(selected.sum()), distinct_lookups=int(first.sum()),
                            repeated_ranks=int(repeated.sum()))
        if code >= 2:
            result[name].update(weight_bytes_uploaded_once=int(sizes[first].sum()),
                                extra_bytes_if_sent_to_each_user=int(sizes[repeated].sum()))
    return result


def main(short, repo):
    here = Path(__file__).resolve().parent
    fixture = short / "kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    source = here / "frontier.json"
    sharing = short / "c4-q8-scaling/expert-sharing.json"
    replay, previous = [json.loads(p.read_bytes()) for p in (source, sharing)]
    assert sha(fixture) == previous["route_file_sha256"] == replay["input_sha256"][fixture.name]
    with np.load(fixture, allow_pickle=False) as f:
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).reshape(-1, 63, 48, 32)
        prices, caps, names = f["host_bytes"], f["slots"], f["names"].tolist()
    results = {}
    for mode, commit in replay["commits"].items():
        classified, sources = native(repo, commit, routes, prices, caps, mode == "decayed")
        prior = replay["schedules"][mode]
        assert prior["source_sha256"] == sources
        assert sha256(classified.tobytes()).hexdigest() == prior["classified_routes_sha256"]
        cases = {}
        for i, name in enumerate(names):
            row = count_window(routes[i, 33:], classified[i, 33:], prices)
            expected = previous["windows"][name]
            assert sum(r["rank_uses"] for r in row.values()) == 30 * 48 * 32
            assert sum(r["distinct_lookups"] for r in row.values()) == sum(expected["expert_layer_steps_by_number_of_users"])
            assert sum(r["rank_uses"] for k, r in row.items() if k != "fixed_gpu") == expected["host_selections"]
            actual = sum(r.get("weight_bytes_uploaded_once", 0) for r in row.values())
            assert actual == sum(s["gpu_weight_bytes"] for s in prior["cases"][name]["late_steps"])
            duplicates = sum(r["repeated_ranks"] for r in row.values())
            local = row["fixed_gpu"]["repeated_ranks"] + row["retained_hit"]["repeated_ranks"]
            cases[name] = dict(counts=row, fraction_of_repeated_ranks_already_on_gpu=local/duplicates,
                gpu_weight_GB_per_step=actual/30e9,
                extra_upload_GB_per_step_if_existing_misses_duplicated=sum(
                    r.get("extra_bytes_if_sent_to_each_user", 0) for r in row.values()) / 30e9)
        results[mode] = cases
    out = dict(checkpoint=replay["checkpoint"], sources={p.name: sha(p) for p in (fixture, source, sharing)},
               cases=results, scope="Archived Q8 routes, same native slot transitions. Duplicate ranks "
               "are additional users of a selected expert in the same grant and layer. Sending a fresh "
               "copy to each user on a miss is a counterfactual holding cache state fixed. Real solo "
               "timings have independent cache histories. These counts measure neither GPU DRAM reads "
               "nor token throughput.")
    (here / "share-by-residency.json").write_text(json.dumps(out, indent=2) + "\n")
    for mode, cases in results.items():
        print(mode, json.dumps(cases["synchronous"]))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
