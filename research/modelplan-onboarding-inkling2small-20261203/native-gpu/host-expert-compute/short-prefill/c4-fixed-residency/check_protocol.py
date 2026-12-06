"""Run the fixed-placement factorial on real loopback Layby, with a native protocol fixture."""

import importlib.util
import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check(short, bench, c4, shard, decay, assets, output):
    sys.path.insert(0, str(shard))
    fixture = load("backing_fixture", shard / "check_protocol.py")

    def extension(
        here, out, common, pipe, sched, step, old, members, heads, ready, output
    ):
        helpers = sys.modules["serving_helpers"]
        host = sys.modules["host_budget_serving"]
        http = load("heldout_http", decay / "heldout_http.py")
        load("visit_serving", assets / "visit_serving.py")
        trial = load("retention_trial", decay / "focused_serving.py")
        experiment = load("fixed_study", HERE / "focused_serving.py")
        for path in assets.glob("*.json"):
            shutil.copyfile(path, here / path.name)
        shutil.copyfile(c4 / "host-budget-launcher", here / "host-budget-launcher")
        helpers.save(
            here / "cache-build.json",
            {
                "binary_sha256": helpers.sha(here / "visit-retention.native"),
                "native_commit": "fixture",
            },
        )
        parent = helpers.read(here / "parent-result.json")
        ref = helpers.read(here / "serving-reference.json")
        helpers.save(
            here / "serving-reference.json",
            dict(ref, placement_sha256=parent["placement_sha256"]),
        )
        study = helpers.read(here / "resident-study.json")
        model = SimpleNamespace(
            PLAN=bench / "verified-host-packs/placement.json",
            MODEL=here,
            mounted=None,
            fill_wave=None,
        )
        loader = SimpleNamespace(HERE=here, install_transport=lambda *_: None)
        engine = SimpleNamespace(HERE=here)
        observed = []

        @contextmanager
        def native(cfg, loader, model, physical, price, dest, width, contexts):
            assert width == 1024 and contexts == ready["session_contexts"]
            selection = helpers.read(dest / "runtime/selection.json")[
                "placement_sha256"
            ]
            (tag,) = [
                name
                for name, arm in study["arms"].items()
                if arm["placement_sha256"] == selection
            ]
            observed.append(tag)
            streams = study["arms"][tag]["host_streams"]
            helpers.save(dest / "ready.json", {"ready": ready})
            helpers.save(
                dest / "weight-backing.json",
                {"bindings": [{"file": n} for n in streams]},
            )
            helpers.save(
                dest / "host-transfer.json",
                {
                    k: dict(v, wire_bytes=0, transfer_mode="verified_host_pack_delta")
                    for k, v in streams.items()
                },
            )
            yield pipe

        def quality(client, *args, **kwargs):
            values = {name: array.copy() for name, array in heads.items()}
            if observed[-1] == "swaps" and client.mode == "decayed_visit_retained_wave":
                values["1-64"][0] += 0.25
            return values, []

        original_write = pipe.write

        def counters(raw):
            original_write(raw)
            request = json.loads(raw)
            if request.get("decode_sessions"):
                retained = (
                    1024
                    if request["expert_schedule"] == "decayed_visit_retained_wave"
                    else 2048
                )
                pipe.reply["counters"].update(
                    immediate_retained_h2d_bytes=retained, deferred_retained_bytes=0
                )

        with (
            patch.object(host, "heldout_http", http),
            patch.object(helpers, "ROOT", here),
            patch.object(pipe, "write", counters),
            patch.object(trial, "verified_grants"),
            patch.object(trial, "load_mixed", native),
            patch.object(trial, "quality", quality),
            patch.object(
                trial,
                "observe_workers",
                lambda *_: lambda forward, spans: (forward(spans), {"fixture": True}),
            ),
        ):
            args = (
                here,
                out,
                common,
                engine,
                None,
                loader,
                model,
                {"1024": None},
                sched,
                step,
                old,
                members,
            )
            experiment.run(*args)
            result = helpers.read(out / "c4-fixed.json")
            assert (
                result["phase"] == "complete"
                and result["full_width"]
                and not result["quality_preserved"]
            )
            assert observed == ["incumbent", "swaps", "incumbent"] and pipe.clears == 20
            assert [l["exact_logits"] for l in result["loads"]] == [28, 27, 28]
            assert all(l["parent_logits_reproduced"] for l in result["loads"])
            rounds = [r for l in result["loads"] for r in l["rounds"]]
            assert len(rounds) == 8 and all(
                r["peak_clients"] == 4
                and r["full_width_continuation_steps"] == 30
                and r["matched_ids"]
                for r in rounds
            )
            assert (
                all(len(pairs) == 2 for pairs in result["comparisons"].values())
                and len(result["comparisons"]) == 3
            )
            experiment.run(*args)
            assert (
                helpers.read(out / "c4-fixed.json") == result
                and pipe.clears == 20
                and len(observed) == 3
            )
        helpers.save(
            output,
            {
                "checkpoint": study["checkpoint"],
                "policy_loads": observed,
                "timed_bursts": len(rounds),
                "warm_bursts": 6,
                "peak_users": 4,
                "full_width_grants_per_timed_burst": 30,
                "exact_heads_by_load": [28, 27, 28],
                "intentional_late_logit_rejected": True,
                "single_native_build": True,
                "cold_resets": pipe.clears,
                "repeated_call_skipped_completed_loads": True,
                "stock_plan_sha256": helpers.sha(model.PLAN),
                "resident_study_sha256": helpers.sha(here / "resident-study.json"),
                "driver_sha256": helpers.sha(HERE / "focused_serving.py"),
                "retention_sha256": helpers.sha(decay / "focused_serving.py"),
                "scope": "Linux CPU. Real placement selection, source hashes, four loopback HTTP/SSE clients. Native-ready event, routing counters and logits are fixtures. Serving performance requires the RTX.",
            },
        )

    fixture.exercise(short, bench, c4, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
