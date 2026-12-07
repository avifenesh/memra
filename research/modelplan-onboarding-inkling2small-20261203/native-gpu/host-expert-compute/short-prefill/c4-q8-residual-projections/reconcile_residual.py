"""Run the residual projection trial only against the verified six-shape baseline."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4-cold-router"))
from reconcile_router import BASE, main


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        evidence = HERE / "residual-plan.json"
        plan = json.loads(evidence.read_bytes())["residual"]
        reference = (HERE.parent / "c4-q8-projections/c4-cold-router.json").read_bytes()
        previous = json.loads(reference)
        assert sha256(reference).hexdigest() == plan["prior_serving_sha256"]
        assert previous["quality"]["six_shapes"]["measured_quality_preserved"] and previous["build"] == plan["native"]
        assert previous["package_sha256"] == plan["prior_package_sha256"]
        proof = json.loads((HERE / "protocol-check.json").read_bytes())
        assert proof["plan_sha256"] == sha256(evidence.read_bytes()).hexdigest()
        assert proof["launcher_sha256"] == sha256((HERE.parent/"c4-decayed-retention/run.py").read_bytes()).hexdigest()
        assert proof["full_width_late_grants"] == 240 and proof["quality_cases_exercised"] and proof["fallback_census_exercised"]
        main(HERE, BASE, evidence)
