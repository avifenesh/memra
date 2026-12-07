"""Queue or collect the qualified four-row operator study under the sponsored GPU lease."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0,str(SHORT / "c4-q8-scaling"))
from reconcile_scaling import BASE, module


def main():
    read = lambda p: json.loads(p.read_bytes())
    digest = lambda p: sha256(p.read_bytes()).hexdigest()
    native, build = read(HERE / "native-source.json"), read(HERE / "build.json")
    for name, identity in native["sha256"].items():
        assert digest(HERE / name) == build["sources"][name] == identity
    for name, identity in build["sources"].items():
        assert digest(HERE / name) == identity
    assert len(build["instructions"]) == 6
    for name, ops in build["instructions"].items():
        barriers = sum(v for k,v in ops.items() if k.startswith("BAR.SYNC"))
        candidate = name.startswith("register_rows")
        assert barriers == (0 if candidate else 2)
        assert "LOCAL:0" in build["resources"][name] and "STACK:0" in build["resources"][name]
        if candidate:
            assert ops["LDG.E.128.CONSTANT"] >= 1
    fixture, gold = read(HERE / "fixtures.json"), read(HERE / "cpu-proof.json")
    assert digest(HERE / "fixtures.json") == gold["fixtures_sha256"]
    assert sum(v["outputs"] for v in gold["suites"].values()) == 138240
    assert digest(HERE / "gate.bf16") == fixture["weights"]["gate"]["receipt"]["source_sha256"]
    trace = read(HERE / "trace-profile.json")
    assert trace["checkpoint"] == fixture["checkpoint"] and set(gold["suites"]) == set(trace["targeted_roles_ms"])
    assert trace["targeted_mean_ms"] > 0
    collector = module("four_row_collector", BASE / "reconcile.py")
    assets = {name: HERE / name for name in ("run.py","build.json","fixtures.json","cpu-proof.json","gate.bf16")}
    collector.reconcile_lane(HERE, assets, "four-row", "four-row-error")


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
