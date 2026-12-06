"""Exercise the cold-expert serving protocol with four real loopback Layby clients."""

from contextlib import contextmanager
import importlib.util
import mmap
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check(short, bench, c4, shard, output):
    sys.path.insert(0, str(shard))
    fixture = load("shard_protocol", shard / "check_protocol.py")
    def extension(here, out, common, pipe, sched, step, old, members, heads, ready, _):
        helpers = sys.modules["serving_helpers"]
        host = sys.modules["host_budget_serving"]
        sys.modules["extent_layout"] = SimpleNamespace(layout=None)
        trial = load("cold_expert_trial", HERE / "focused_serving.py")
        policy = short / "retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json"
        shutil.copyfile(policy, here / "expert-policy.json")
        expected = dict(checkpoint=common["checkpoint"], shard_sha256="fixture", policy_sha256="fixture")
        helpers.save(here / "overlay-qualified.json", expected)
        @contextmanager
        def layout(runtime, dest, engine, loader, model):
            (dest / "runtime").mkdir()
            yield {}
        @contextmanager
        def native(cfg, loader, model, plan, price, dest, width, contexts):
            assert width == 1024 and contexts == ready["session_contexts"]
            directory = dest / "complete-expert-overlay"
            directory.mkdir()
            path = directory / "experts.safetensors"
            path.write_bytes(bytes(4096))
            helpers.save(dest / "ready.json", dict(ready=ready))
            helpers.save(dest / "overlay-build.json", expected)
            with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ):
                yield pipe
        history = []
        bad = False
        def quality(*args, **kwargs):
            result = {k:v.copy() for k,v in heads.items()}
            if bad:
                result["1-64"][0] += 0.25
            return result, []
        with (patch.object(host, "heldout_http", sys.modules["heldout_http"]),
              patch.object(helpers, "ROOT", here), patch.object(trial, "verified_grants"),
              patch.object(trial, "layout", layout), patch.object(trial, "load_mixed", native),
              patch.object(trial, "quality", quality),
              patch.object(trial, "observe_workers", lambda *_: lambda forward, spans: (forward(spans), {"fixture":True}))):
            for bad in (False, True):
                trial.run(here, out, common, None, None, None, None, {"1024":{}}, sched, step, old, members)
                report = helpers.read(out / "c4-cold-experts.json")
                assert report["quality_preserved"] == (not bad)
                assert report["exact_heads"] == (27 if bad else 28)
                assert len(report["rounds"]) == 2
                assert all(r["ids_match_control"] and r["peak_clients"] == 4 and
                           r["full_width_continuation_steps"] == 30 and r["late_cpu"]["complete"]
                           for r in report["rounds"])
                history.append(report["exact_heads"])
        helpers.save(output, dict(checkpoint=expected["checkpoint"], four_http_clients=True,
                     runs=2, warm_bursts=2, measured_bursts=4, all_measured_full_width_grants=30,
                     exact_reference_heads=history, changed_late_logit_detected=True, driver_sha256=helpers.sha(HERE/"focused_serving.py"),
                     scope="Real loopback HTTP/SSE and CPU counters, fixture native events and logits."))
    fixture.exercise(short, bench, c4, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
