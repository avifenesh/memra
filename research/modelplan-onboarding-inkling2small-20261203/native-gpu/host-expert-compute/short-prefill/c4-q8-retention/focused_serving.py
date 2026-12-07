"""Compare expert retention using the fastest quality-matched Q8/Q8 dispatch from the prior run."""

from statistics import mean

import retention_trial
from serving_helpers import read


def select(reference):
    eligible = [arm for arm in reference["timed_arms"] if reference["quality"][arm]["measured_quality_preserved"]]
    rates = {arm: [r["continuation_aggregate_tok_s"] for r in reference["trial"]["rounds"] if r["arm"] == arm]
             for arm in eligible}
    assert rates and all(len(values) == 2 for values in rates.values())
    arm = max(rates, key=lambda k: mean(rates[k]))
    counts = {tuple(v) for r in reference["trial"]["rounds"] if r["arm"] == arm for v in r["late_dispatch_counts"]}
    assert len(counts) == 1
    return dict(arm=arm, rules=reference["rules"][arm], dispatch=counts.pop(), overlay=reference["overlay"])


def run(here, out, common, *args):
    previous = read(here/"q8-projection-result.json")
    assert previous["phase"] == "complete" and previous["cache"] == "q8"
    assert previous["checkpoint"] == common["checkpoint"] and previous["gpu"] == common["gpu"]
    return retention_trial.run(here, out, common, *args, cold_q8=select(previous))
