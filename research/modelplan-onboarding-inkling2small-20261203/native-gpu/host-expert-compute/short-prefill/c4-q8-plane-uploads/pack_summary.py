"""Compare the four gather schedules within each counterbalanced sweep."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
MODES = ("native", "one", "two", "three")


def summarize(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    assert len(data["groups"]) == 29 and sum(data["groups"]) == 95
    assert data["bytes"] == 1_238_146_560 and data["workers"] == 4
    rounds = {}
    for run in data["runs"]:
        n, mode = run["round"], run["mode"]
        assert run["reverse"] == (n > 4)
        assert sorted(b["batch"] for b in run["batches"]) == list(range(29))
        # The Rust receipt stores cumulative end offsets for each submission.
        assert sum(b["phase_bytes"][-1] for b in run["batches"]) == data["bytes"]
        assert all(b["phase_bytes"] == sorted(set(b["phase_bytes"])) for b in run["batches"])
        stages = {"native":1,"one":1,"two":2,"three":3}[mode]
        assert all(len(b["stages_ns"]) == stages for b in run["batches"])
        stages_ms = [sum(b["stages_ns"][i] for b in run["batches"])/1e6 for i in range(stages)]
        assert mode not in rounds.setdefault(n, {})
        rounds[n][mode] = dict(total_ms=sum(stages_ms), first_stage_ms=stages_ms[0])
    assert set(rounds) == set(range(1,9)) and all(set(r)==set(MODES) for r in rounds.values())
    medians = {}
    for tag, indices in (("all",range(1,9)),("forward",range(1,5)),("reverse",range(5,9))):
        medians[tag] = {mode:dict(total_ms=median(rounds[n][mode]["total_ms"] for n in indices),
            first_stage_ms=median(rounds[n][mode]["first_stage_ms"] for n in indices),
            paired_delta_vs_native_ms=median(rounds[n][mode]["total_ms"]-rounds[n]["native"]["total_ms"] for n in indices))
            for mode in MODES}
    return dict(measurement_sha256=sha256(raw).hexdigest(),rounds=rounds,medians=medians)


if __name__ == "__main__":
    print(json.dumps({name:summarize(HERE/(name+".json")) for name in ("pack-timing","pack-repeat")},indent=2))
