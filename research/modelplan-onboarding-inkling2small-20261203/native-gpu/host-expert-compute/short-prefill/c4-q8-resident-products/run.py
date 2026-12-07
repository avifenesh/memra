"""Run paired four-client expert products with the qualified resident-first executable."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASE = "cae63cec5614950da17b306e90f37a51167339de78ba30abd162ba98e654254a"
PINNED = "2010dbb9d6e90a6853d7f703152978309d8a54351daccb5e0ed769b26072d5b7"
WINNER = "7d95b3e8c43b7d45cc9991b212e4bff804a9bc7a1c61847a75b5b97b712c7451"


def verify_result(report):
    pairs = [("resident_first", "shared_fused")]
    assert report["phase"] == "complete" and report["timed_pairs"] == [
        list(pair) for pair in pairs
    ]
    assert set(report["quality"]) == {"resident_first", "shared_fused"}
    for a, b in pairs:
        trial = report["trials"][b]
        assert trial["phase"] == "complete" and [r["arm"] for r in trial["rounds"]] == [
            a,
            b,
            b,
            a,
        ]
        assert all(r["full_width_continuation_steps"] == 30 for r in trial["rounds"])
    if all(v["exact_http_paths"] for v in report["quality"].values()):
        assert len(report["activity"]["steps"]) == len(report["product_activity"]) == 4


def preflight(runtime, package):
    import focused_serving as serving

    proof = json.loads((runtime / "winner-control.json").read_bytes())
    rules = json.loads((runtime / "eight-projections.json").read_bytes())["rules"][
        "eight"
    ]
    assert len(rules) == 8 and len(proof["grants"]) == 63
    assert (
        hashlib.sha256((runtime / "visit-retention.native").read_bytes()).hexdigest()
        == proof["binary_sha256"]
    )
    messages = []
    pipe = SimpleNamespace(
        pid=0, stdout=None, stdin=SimpleNamespace(write=messages.append)
    )
    for arm in serving.MODES:
        client = serving.Admission(
            serving.DecodeOptions(
                SimpleNamespace(proc=pipe, stdin=pipe.stdin), arm, True
            ),
            "decayed_visit_retained_wave",
            segmented_uploads=False,
            projection_rules=rules,
        )
        client.write(json.dumps({"decode_sessions": [[s, 15 + s] for s in range(4)]}))
        request = json.loads(messages[-1])
        assert (
            request["expert_wave_transfer"] == "overlap_gather_grouped_resident_first"
        )
        assert request["expert_schedule"] == "decayed_visit_retained_wave"
        assert request["joint_q8_attention"] and request["router_shortlist"]
        assert (
            request["grouped_expert_products"]
            == request["mapped_gate_up"]
            == (arm == "shared_fused")
        )
        assert len(request["small_bf16_projections"]) == 8
        client.write(json.dumps({"reset_session": 0}))
        assert json.loads(messages[-1]) == {"reset_session": 0}
    return dict(
        package_sha256=package,
        native_commit=proof["native_commit"],
        binary_sha256=proof["binary_sha256"],
        request_checks=len(messages),
        verified_archived_grants=len(proof["grants"]),
    )


def main(package, out, check_only=False):
    engine = ROOT / "engine"
    base = engine / f"memra-mel-kv-c4-k8v5-{BASE[:16]}"
    pinned = engine / f"memra-mel-c4-q8-pinned-retained-{PINNED[:16]}"
    path = base / "run.py"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "7ac6f891f4e5bb49bee3ed865652b3d389c0b655336c318a960db3d7b862bac9"
    )
    spec = importlib.util.spec_from_file_location("baseline_driver", path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    own = baseline.verify(HERE, package)
    baseline.verify(base, BASE)
    files = baseline.verify(pinned, PINNED)
    winner = engine / f"memra-mel-c4-q8-joint-resident-{WINNER[:16]}"
    inherited = baseline.verify(winner, WINNER)
    control = engine / f"memra-mel-serving-77-{baseline.CONTROL[:16]}"
    baseline.verify(control, baseline.CONTROL)
    composition = json.loads((control / "comparison.json").read_bytes())
    sources = {name: pinned / name for name in files if name != "run.py"}
    sources.update({name: winner / name for name in inherited if name != "run.py"})
    sources.update({name: HERE / name for name in own if name != "run.py"})
    for name in ("armed.json", "host-budget-launcher"):
        sources[name] = base / name
    composition["overrides"].update({name: name for name in sources})
    with tempfile.TemporaryDirectory(prefix="resident-first-", dir=engine) as temp:
        overlay, runtime = Path(temp) / "overlay", Path(temp) / "runtime"
        overlay.mkdir()
        runtime.mkdir()
        for name in set(composition["overrides"].values()):
            os.link(sources.get(name, control / name), overlay / name)
        compose = baseline.module("archived_composer", control / "run.py").compose
        identity = compose(
            engine / composition["parent_directory"], overlay, runtime, composition
        )
        sys.path[:0] = [
            str(runtime),
            str(engine / "layby-python-aiohttp-3.12.15"),
            str(engine / "mel-runtime-py313/deps"),
        ]
        if check_only:
            return preflight(runtime, package)
        baseline.module("visit_trial", runtime / "run.py").main(
            identity, out, backed_package=package
        )
    verify_result(json.loads((out / "c4-resident-products.json").read_bytes()))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--preflight":
        print(json.dumps(main(sys.argv[2], None, check_only=True)))
        sys.exit(0)
    out = ROOT / "results" / HERE.name
    out.mkdir(parents=True, exist_ok=True)
    try:
        main(sys.argv[1], out)
    except Exception:
        path = out / "c4-error.pending"
        path.write_text(
            json.dumps(dict(package_sha256=sys.argv[1], error=traceback.format_exc()))
            + "\n"
        )
        path.replace(out / "c4-error.json")
        raise
