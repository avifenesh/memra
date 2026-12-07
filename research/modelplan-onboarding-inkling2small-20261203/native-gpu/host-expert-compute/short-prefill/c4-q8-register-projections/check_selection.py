"""Check that paired query/gate shapes share a decision and withheld timings never select an arm."""

import json
from pathlib import Path
from selection import select

HERE = Path(__file__).resolve().parent


def check():
    fixture, gold, trace = [json.loads((HERE / n).read_bytes()) for n in ("fixtures.json","cpu-proof.json","trace-profile.json")]
    report = dict(phase="complete", checkpoint=fixture["checkpoint"], arms=["stock","paired","a","b","c","d"], suites={})
    for role, reference in gold["suites"].items():
        times = []
        for i in range(24):
            # A wins on query alone, B wins on gate alone. Only B improves both on average.
            a = 0.4 if role == "query" else 2.5
            b = 0.8 if role == "query" else 0.6
            times.append([1, 1.1, a, b if i < 12 or i < 18 else 1.4, 0.01 if i >= 12 else 2, 1.2])
        sample = dict(exact=True, checked_outputs=reference["outputs"], output_sha256=reference["output_sha256"],
                      concurrent_rows=4, raw_ms=times)
        report["suites"][role] = dict(cold=sample, warm=sample)
    decisions = select(report,fixture,gold,trace)
    assert len(decisions) == 3 and all(row["selected"] == "b" for row in decisions)
    group = next(row for row in decisions if row["outputs"] == 6144)
    assert set(group["roles"]) == {"query", "gate"} and not group["improves_both_cold_orders"]
    report["suites"]["router"]["cold"]["output_sha256"] = "incorrect"
    try:
        select(report,fixture,gold,trace)
    except AssertionError:
        pass
    else:
        raise AssertionError("accepted a different FP32 result")
    return dict(one_rule_per_shape=True, withheld_winner_ignored=True, reverse_regression_detected=True,
                changed_output_rejected=True)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
