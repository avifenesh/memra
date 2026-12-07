"""Keep the Q8/Q8 projection winner fixed in the same-load cache scoring trial."""

import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0,str(SHORT/"c4-cold-router"))
from reconcile_router import BASE, module


def main():
    previous = SHORT/"c4-q8-projections"
    source = previous/"c4-cold-router.json"
    if not source.is_file():
        return
    result = json.loads(source.read_bytes())
    if result["phase"] != "complete":
        return
    assert result["package_sha256"] == json.loads((previous/"job.json").read_bytes())["package_sha256"]
    assert result["cache"] == "q8" and any(q["measured_quality_preserved"] for q in result["quality"].values())
    decayed = SHORT/"c4-decayed-retention"
    collector = module("kv_collector",BASE/"reconcile.py")
    launcher = module("retention_composer", HERE/"run.py")
    first_manifest = HERE/"first-package/files.json"
    assert collector.sha(first_manifest) == launcher.PRIOR
    prior = json.loads(first_manifest.read_bytes())
    proof = json.loads((HERE/"protocol-check.json").read_bytes())
    assert proof["driver_sha256"] == collector.sha(HERE/"focused_serving.py") and proof["checked_late_steps"] == 240
    assert proof["core_sha256"] == collector.sha(decayed/"focused_serving.py")
    build = json.loads((decayed/"cache-build.json").read_bytes())
    original_files = json.loads((decayed/"files.json").read_bytes())
    assert collector.sha(decayed/"visit-retention.native") == build["binary_sha256"] == original_files["visit-retention.native"]
    assert prior["visit-retention.native"] == build["binary_sha256"]
    assert prior["q8-projection-result.json"] == collector.sha(source)
    assert prior["retention_trial.py"] == proof["core_sha256"] and prior["focused_serving.py"] == proof["driver_sha256"]
    assets = {"run.py": HERE/"run.py", "focused_serving.py": HERE/"focused_serving.py",
              "cache_control.py": BASE/"focused_serving.py"}
    assert collector.sha(assets["cache_control.py"]) == json.loads((SHORT/"c4-q8-pinned-retained/files.json").read_bytes())["cache_control.py"]
    collector.reconcile_lane(HERE, assets,"c4-retention","c4-error")


if __name__ == "__main__":
    with (HERE/"reconcile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
