"""Compose the Q8 serving runtime with the combined joint-attention and shortlist binary."""

from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
BASE = "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"
PINNED = "2010dbb9d6e90a6853d7f703152978309d8a54351daccb5e0ed769b26072d5b7"


def verify_result(report):
    arms = ("joint", "joint_shortlist", "joint_shortlist_decay")
    pairs = [[arms[0], arms[1]], [arms[1], arms[2]], [arms[0], arms[2]]]
    assert report["phase"] == "complete" and report["timed_pairs"] == pairs
    assert set(report["quality"]) == set(arms)
    for a, b in pairs:
        trial = report["trials"][f"{a}-to-{b}"]
        assert trial["phase"] == "complete" and [r["arm"] for r in trial["rounds"]] == [a, b, b, a]
        assert all(r["full_width_continuation_steps"] == 30 for r in trial["rounds"])
    if all(q["exact_http_paths"] for q in report["quality"].values()):
        assert {(s["arm"], s["position"]) for s in report["activity"]["steps"]} == {(a,p) for a in arms for p in (34,36)}
        assert len(report["router_and_attention"]) == 6


def main(package, out):
    base = ENGINE / f"memra-mel-kv-c4-k8v5-{BASE[:16]}"
    pinned = ENGINE / f"memra-mel-c4-q8-pinned-retained-{PINNED[:16]}"
    path = base / "run.py"
    assert sha256(path.read_bytes()).hexdigest() == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    spec = importlib.util.spec_from_file_location("kv_driver", path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    own = loader.verify(HERE, package)
    loader.verify(base, BASE)
    inherited = loader.verify(pinned, PINNED)
    control = ENGINE / f"memra-mel-serving-77-{loader.CONTROL[:16]}"
    loader.verify(control, loader.CONTROL)
    composition = json.loads((control / "comparison.json").read_bytes())
    sources = {name: pinned / name for name in inherited if name != "run.py"}
    sources["pinned_trial.py"] = sources["focused_serving.py"]
    sources.update({name: HERE / name for name in own if name != "run.py"})
    for name in ("armed.json", "host-budget-launcher"):
        sources[name] = base / name
    composition["overrides"].update({name:name for name in sources})
    with tempfile.TemporaryDirectory(prefix="joint-shortlist-c4-", dir=ENGINE) as temp:
        overlay, runtime = Path(temp)/"overlay", Path(temp)/"runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(sources.get(name, control/name), overlay/name)
        compose = loader.module("serving_composer", control/"run.py").compose
        identity = compose(ENGINE/composition["parent_directory"], overlay, runtime, composition)
        sys.path[:0] = [str(runtime), str(ENGINE/"layby-python-aiohttp-3.12.15"), str(ENGINE/"mel-runtime-py313/deps")]
        loader.module("visit_trial", runtime/"run.py").main(identity, out, backed_package=package)
    verify_result(json.loads((out/"c4-joint-shortlist.json").read_bytes()))


if __name__ == "__main__":
    output = ENGINE.parent/"results"/HERE.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        main(sys.argv[1], output)
    except Exception:
        pending = output/"c4-error.pending"
        pending.write_text(json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc())) + "\n")
        pending.replace(output/"c4-error.json")
        raise
