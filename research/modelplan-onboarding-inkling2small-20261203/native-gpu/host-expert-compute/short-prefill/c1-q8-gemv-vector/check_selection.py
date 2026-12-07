"""Reject changed CPU outputs and make sure held-back timings cannot choose the arm."""

from copy import deepcopy
import json
from pathlib import Path
from selection import select

HERE = Path(__file__).resolve().parent


def test():
    scope = {
        "checkpoint": "fixture",
        "suites": {"s": {"matched_mean_ms": 2.0, "matching_layers": [0, 1]}},
    }
    ref = {"suites": {"s": {"output_sha256": "reference", "outputs": 8}}}
    sample = {
        "phase": "complete",
        "checkpoint": "fixture",
        "gpu_before": "gpu, id",
        "package_sha256": "a",
        "arms": ["stock", "first", "second"],
    }
    rows = [[10, 5, 8] for _ in range(6)] + [[10, 9, 1] for _ in range(6)]
    r = dict(exact=True, checked_outputs=8, output_sha256="reference", raw_ms=rows)
    sample["suites"] = {"s": {"warm": deepcopy(r), "cold": r}}
    other = deepcopy(sample)
    other["package_sha256"] = "b"
    other["arms"] = ["stock", "third", "fourth"]
    chosen = select([sample, other], ref, scope)["s"]
    assert (
        chosen["selected"]["arm"] == "first"
        and abs(chosen["projected_gpu_ms_saved"] - 0.2) < 1e-12
    )
    other["suites"]["s"]["warm"]["output_sha256"] = "corrupt"
    try:
        select([sample, other], ref, scope)
    except AssertionError:
        pass
    else:
        raise AssertionError("accepted a mismatched output")
    (HERE / "selection-check.json").write_text(
        json.dumps(
            dict(
                mismatched_reference_rejected=True,
                training_selection_ignored_held_back_winner=True,
                fixture_estimate_ms_saved=chosen["projected_gpu_ms_saved"],
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    test()
