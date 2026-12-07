"""Select an operator per exact geometry on balanced training rounds and price the held-back rounds."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import argparse

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "c1-q8-gemv"


def read(path):
    return json.loads(path.read_bytes())


def paired(rows, index):
    return median(row[0] / row[index] for row in rows)


def select(reports, reference, scope):
    assert reports and len({r["package_sha256"] for r in reports}) == len(reports)
    assert all(
        report["phase"] == "complete" and report["checkpoint"] == scope["checkpoint"]
        for report in reports
    )
    assert len({report["gpu_before"].split(",")[1].strip() for report in reports}) == 1
    results = {}
    for suite, gold in reference["suites"].items():
        qualified = []
        for report in reports:
            arms = report["arms"]
            count = len(arms)
            assert arms[0] == "stock" and len(set(arms)) == count
            phases = report["suites"][suite]
            assert set(phases) == {"warm", "cold"}
            for phase in phases.values():
                assert (
                    phase["exact"]
                    and phase["output_sha256"] == gold["output_sha256"]
                    and phase["checked_outputs"] == gold["outputs"]
                )
                assert len(phase["raw_ms"]) >= 4 * count and all(
                    len(row) == count and all(val > 0 for val in row)
                    for row in phase["raw_ms"]
                )
            cold, warm = [phases[mode]["raw_ms"] for mode in ("cold", "warm")]
            for index, arm in enumerate(arms):
                if arm == "same_geometry":
                    continue
                # One forward and one reverse order cycle choose the candidate. The next
                # two cycles estimate improvement without letting the selector see them.
                train = cold[: 2 * count]
                test = cold[2 * count : 4 * count]
                test_warm = warm[2 * count : 4 * count]
                qualified.append(
                    dict(
                        arm=arm,
                        package_sha256=report["package_sha256"],
                        training_cold_speedup=paired(train, index),
                        validation_cold_forward_speedup=paired(test[:count], index),
                        validation_cold_reverse_speedup=paired(test[count:], index),
                        validation_cold_speedup=paired(test, index),
                        validation_warm_speedup=paired(test_warm, index),
                        held_back_rounds=len(test),
                    )
                )
        winner = max(qualified, key=lambda trial: trial["training_cold_speedup"])
        observed = scope["suites"][suite]["matched_mean_ms"]
        speed = winner["validation_cold_speedup"]
        results[suite] = dict(
            selected=winner,
            all_arms=qualified,
            matching_layers=scope["suites"][suite]["matching_layers"],
            current_gpu_ms=observed,
            projected_gpu_ms_saved=observed * (1 - 1 / speed),
        )
    return results


def main(scalar_only=False):
    paths = [p / "solo-gemv.json" for p in ((BASE,) if scalar_only else (BASE, HERE))]
    if any(not p.exists() for p in paths):
        return
    reports = list(map(read, paths))
    if any(r["phase"] != "complete" for r in reports):
        return
    for report, path in zip(reports, paths):
        assert (
            report["package_sha256"] == read(path.parent / "job.json")["package_sha256"]
        )
    assert reports[0]["cpu_proof_sha256"] == sha256((BASE / "cpu-proof.json").read_bytes()).hexdigest()
    assert reports[0]["build_sha256"] == sha256((BASE / "build.json").read_bytes()).hexdigest()
    reference = read(BASE / "cpu-proof.json")
    scope = read(HERE / "applicability.json")
    result = select(reports, reference, scope)
    data = dict(
        checkpoint=scope["checkpoint"],
        sources=[sha256(p.read_bytes()).hexdigest() for p in paths],
        selection=result,
        scope="Candidates are selected by their training median relative to their own stock control, with cold layers as the serving hypothesis. Held-back forward and reverse orders and warm performance are reported separately. Timing projections apply only to complete matching groups; quality and end-to-end gains require a cumulative shortlist serving run.",
    )
    target = (BASE / "scalar-selection.json") if scalar_only else (HERE / "selection.json")
    tmp = target.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scalar-only", action="store_true")
    main(parser.parse_args().scalar_only)
