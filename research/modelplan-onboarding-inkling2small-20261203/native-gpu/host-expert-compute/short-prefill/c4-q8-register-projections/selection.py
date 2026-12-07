"""Choose one implementation per native projection shape using independent timed rounds."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def select(report, fixture, oracle, trace):
    assert report["phase"] == "complete" and report["checkpoint"] == fixture["checkpoint"] == trace["checkpoint"]
    arms = report["arms"]
    count = len(arms)
    assert count == len(set(arms)) == 6 and arms[0] == "stock"
    assert set(fixture["suites"]) == set(report["suites"]) == set(oracle["suites"]) == set(trace["targeted_roles_ms"])
    geometries = {}
    for role, result in report["suites"].items():
        key = tuple(fixture["weights"][role]["receipt"]["shape"])
        geometries.setdefault(key, []).append(role)
        for phase in ("cold", "warm"):
            sample = result[phase]
            gold = oracle["suites"][role]
            assert sample["exact"] and sample["output_sha256"] == gold["output_sha256"]
            assert sample["checked_outputs"] == gold["outputs"] and sample["concurrent_rows"] == 4
            assert len(sample["raw_ms"]) == 4 * count and all(
                len(row) == count and all(x > 0 for x in row) for row in sample["raw_ms"])

    decisions = []
    for (n, k), roles in sorted(geometries.items()):
        cost = sum(trace["targeted_roles_ms"][role] for role in roles)

        def cost_ratios(index, phase):
            # Query and gate use the same native shape rule. Apply one candidate
            # to both and price its ratios by the respective measured GPU time.
            rows = []
            for i in range(4 * count):
                relative_ms = 0
                for role in roles:
                    samples = report["suites"][role][phase]["raw_ms"][i]
                    relative_ms += trace["targeted_roles_ms"][role] * samples[index] / samples[0]
                rows.append(relative_ms / cost)
            return rows

        ratios = [cost_ratios(index, "cold") for index in range(count)]
        train = [median(v[:2 * count]) for v in ratios]
        index = min(range(count), key=lambda i: train[i])
        cold = ratios[index][2 * count:]
        forward, reverse = median(cold[:count]), median(cold[count:])
        warm = cost_ratios(index, "warm")[2 * count:]
        decision = index != 0 and max(forward, reverse) < 1
        decisions.append(dict(outputs=n, inputs=k, rows=4, roles=roles, matched_mean_ms=cost,
                              selected=arms[index], training_cold_cost_ratio=dict(zip(arms, train)),
                              validation_cold_forward_speedup=1/forward, validation_cold_reverse_speedup=1/reverse,
                              validation_warm_speedup=1/median(warm), improves_both_cold_orders=decision,
                              projected_ms_saved=cost*(1-median(cold)),
                              validation_roles={role: median(row[0]/row[index] for row in
                                  report["suites"][role]["cold"]["raw_ms"][2*count:]) for role in roles}))
    return decisions


def main():
    path = HERE / "four-row.json"
    if not path.is_file():
        return
    read = lambda p: json.loads(p.read_bytes())
    report = read(path)
    if report["phase"] != "complete":
        return
    assert report["package_sha256"] == read(HERE / "job.json")["package_sha256"]
    files = [HERE / name for name in ("fixtures.json", "cpu-proof.json", "trace-profile.json")]
    rows = select(report, *map(read, files))
    data = dict(package_sha256=report["package_sha256"], decisions=rows,
                source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in [path,*files]},
                scope="The first forward/reverse order cycles select one kernel per shape. The second two cycles evaluate "
                "that choice on both input batches. Cold-layer time saved is an operator projection across 48 layers. "
                "The serving run must establish cumulative performance and model quality.")
    tmp = HERE / "selection.pending"
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(HERE / "selection.json")


if __name__ == "__main__":
    main()
