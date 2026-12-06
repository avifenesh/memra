"""Run the crossover through real loopback Layby clients with a position-checked native stand-in."""

from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def exercise(short, bench, c4, output, extension=None):
    shard = short / "sharding"
    visits = short / "retained-transfer/divergence/native-visits"
    registered = shard / "registered-wave/serving"
    for folder in (
        registered,
        visits,
        shard / "prefill-banks",
        shard / "prefill-overlap",
        shard / "prefill-budget",
        shard / "gather-affinity",
        shard / "wave-cache",
        Path(__file__).with_name("device-preload"),
        visits / "native-homes/shard-pair",
    ):
        sys.path.insert(0, str(folder))
    helpers = load("serving_helpers", shard / "host-schedule/serving/run.py")
    quality = load("quality_helpers", shard / "expert-reuse/serving/run.py")
    old = load("encoder", short / "transfer_profile.py")
    standin = load("protocol_fixture", short / "joint-decode/check_protocol.py")
    sched = load(
        "verified_grant_scheduler", short / "layer-prefill/prefill_scheduler.py"
    )
    sys.modules["grant_scheduler"] = sched
    http = load("heldout_http", c4 / "heldout_http.py")
    load("visit_serving", c4 / "visit_serving.py")
    load("host_budget_serving", visits / "host_budget_serving.py")
    load("gather_affinity", visits / "native-homes/shard-pair/gather_affinity.py")
    sys.modules["placement_trial"] = SimpleNamespace(snapshot=lambda pid: [pid])
    cache_control = load("cache_control", c4 / "focused_serving.py")
    trial = load("c4_shard_trial", Path(__file__).with_name("focused_serving.py"))
    from check_budget_serving import prompt_ids
    from host_pack import copy_ranges

    class Pipe(standin.Pipe):
        pid = os.getpid()

        def write(self, raw):
            r = json.loads(raw)
            if "cold_decode_cache" in r:
                assert (
                    r["cold_decode_cache"]
                    and not r["decode_cache"]
                    and r["max_tokens"] == 0
                    and len(r["tokens"]) == 1
                )
                self.clears += 1
                self.reply = dict(event="done", tokens=[], prompt_tokens=1)
                return
            if "decode_sessions" in r:
                r.setdefault("segmented_uploads", False)
            super().write(json.dumps(r))
            if "counters" in self.reply:
                self.reply["counters"].update(
                    expert_upload_bytes=4096,
                    expert_upload_calls=1,
                    small_bf16_projections=1,
                    grouped_bf16_launches=1,
                    ranked_visit_layers=48,
                    gathered_prepare_ns=1200,
                    gathered_upload_waves=1,
                    gathered_upload_bytes=4096,
                    gathered_wait_ns=0,
                    copy_stream_waves=1,
                )

    def step(client, slot, ids, decoding, emit):
        assert decoding and emit and ids == [slot]
        pos = client.proc.positions[slot]
        client.proc.positions[slot] += 1
        return (
            [slot],
            None,
            dict(
                starting_position=pos,
                prompt_tokens=1,
                expert_upload_bytes=0,
                expert_upload_calls=0,
                expert_cache_hits=0,
                expert_cache_misses=0,
            ),
        )

    panel = helpers.read(bench / "verified-host-packs/panel.json")["members"]
    protocol = helpers.read(c4 / "armed.json")
    member_by_case = {m["case"]: m for m in panel}
    cohort = [member_by_case[n] for n in protocol["cases"]]
    physical = helpers.read(Path(__file__).with_name("verified.json"))
    heads = {
        f"{i}-{p}": np.array([1, 5, 2, 0], dtype="<f4")
        for i in range(4)
        for p in cache_control.POSITIONS
    }
    base_heads = quality.differences(heads, heads)
    ids = {m["case"]: [i] * 64 for i, m in enumerate(cohort)}
    ready = dict(
        session_contexts=protocol["session_contexts"],
        session_state_bytes=[0] * 4,
        full_kv_format="k8v5",
        window_kv_format="k8v5",
        fixed_experts=6614,
        expert_preload_bytes=100,
        shared_expert_upload_bytes=200,
        normalization_workspace_bytes=300,
        expert_codebook="mul1",
    )
    fixture_model = SimpleNamespace(fill_wave=None)
    with tempfile.TemporaryDirectory() as temp:
        here = Path(temp)
        out = here / "results"
        out.mkdir()
        native = here / "visit-retention.native"
        native.symlink_to(Path("/proc/self/exe").resolve())
        shutil.copyfile(c4 / "armed.json", here / "armed.json")
        helpers.save(here / "routes.json", dict(members=panel))
        http.prepare(
            short / "joint-decode/package/layby_bridge.py",
            bench / "verified-host-packs/layby_replay.py",
            here,
        )
        common = dict(
            checkpoint=physical["checkpoint"], gpu="stand-in", package_sha256="fixture"
        )
        common["gather_cpus"] = sorted(os.sched_getaffinity(0))[:4]
        common["expert_cpus"] = []
        gather_dir = Path(__file__).with_name("decode-gather")
        methods = c4 / "cpu-gather"
        library = methods / "host-gather.so"
        if not library.is_file():
            library = methods / "target/release/libinkling_c4_gather_profile.so"
        for source, name in [
            (gather_dir / "fixture.json", "decode-gather-fixture.json"),
            (methods / "profile.py", "host_gather_profile.py"),
            (library, "host-gather.so"),
        ]:
            shutil.copyfile(source, here / name)
        load("host_gather_profile", here / "host_gather_profile.py")
        wave_fixture = helpers.read(here / "decode-gather-fixture.json")
        helpers.save(here / "physical-verification.json", physical)
        shutil.copyfile(
            Path(__file__).with_name("device-preload") / "plan.json",
            here / "device-preload-plan.json",
        )
        helpers.save(
            here / "serving-reference.json",
            dict(control_ids=ids, policy_sha256=physical["policy_sha256"]),
        )
        helpers.save(
            here / "parent-result.json",
            dict(
                **common,
                phase="complete",
                protocol_sha256=helpers.sha(here / "armed.json"),
                concurrency=4,
                placement_sha256=physical["original_placement_sha256"],
                policy_sha256=physical["policy_sha256"],
                build=dict(binary_sha256=helpers.sha(native)),
                arms=dict(
                    k8v5=dict(
                        ready=ready, rounds=[dict(generated_ids=ids)], heads=base_heads
                    )
                ),
            ),
        )
        pipe = Pipe()
        pipe.clears = 0
        order = []

        @contextmanager
        def layout(here, dest, arm, *args):
            tag = "control" if arm == "control" else "candidate"
            selected = physical["arms"][tag]
            order.append(tag)
            (dest / "runtime").mkdir()
            helpers.save(
                dest / "runtime/selection.json",
                {"placement_sha256": selected["placement_sha256"]},
            )
            helpers.save(
                dest / "weight-backing.json",
                dict(bindings=[dict(file=n) for n in selected["files"]]),
            )
            with (
                tempfile.TemporaryDirectory(dir="/dev/shm") as ram,
                tempfile.TemporaryDirectory(dir=bench) as disk,
            ):
                fixture_model.MODEL = Path(ram)
                for name, group in wave_fixture["by_file"].items():
                    actual = (
                        Path(disk) if name in selected["files"] else Path(ram)
                    ) / name
                    with (
                        (bench / "combined-memory-backup/mel-full-source" / name).open(
                            "rb"
                        ) as src,
                        actual.open("wb") as dst,
                    ):
                        dst.truncate(os.fstat(src.fileno()).st_size)
                        for row in group["sample"]:
                            spans = [
                                (lo, hi)
                                for file, lo, hi in row["ranges"]
                                if file == name
                            ]
                            assert copy_ranges(src.fileno(), spans, dst.fileno()) == (
                                row["sha256"],
                                row["bytes"],
                            )
                    if name in selected["files"]:
                        (Path(ram) / name).symlink_to(actual)
                yield dict(required_file_backing=selected["files"]), {}

        @contextmanager
        def mixed(cfg, loader, model, spec, price, dest, width, contexts):
            helpers.save(dest / "ready.json", dict(ready=ready))
            helpers.save(dest / "host-transfer.json", {})
            assert (dest / "runtime/cache-format").read_text() == "k8v5"
            yield pipe

        def fake_quality(*args, **kwargs):
            val = {k: a.copy() for k, a in heads.items()}
            if order[-1] == "candidate":
                val["1-64"][0] += 0.25
            return val, []

        def observe(pid, tids):
            return lambda forward, spans: (forward(spans), {"fixture": True})

        with (
            prompt_ids(pipe, cohort, step) as native_step,
            patch.object(trial, "layout", layout),
            patch.object(trial, "load_mixed", mixed),
            patch.object(trial, "quality", fake_quality),
            patch.object(trial, "verified_grants"),
            patch.object(trial, "observe_workers", observe),
        ):
            if extension is not None:
                return extension(here, out, common, pipe, sched, native_step, old, panel, heads, ready, output)
            trial.run(
                here,
                out,
                common,
                None,
                None,
                None,
                fixture_model,
                {"1024": None},
                sched,
                native_step,
                old,
                panel,
            )
            result = helpers.read(out / "c4-backing.json")
            assert result["phase"] == "complete" and result["full_width"]
            assert not result["quality_preserved"] and [
                l["exact_heads"] for l in result["loads"]
            ] == [28, 27, 28]
            assert all(
                r["matched_ids"]
                and r["peak_clients"] == 4
                and r["full_width_continuation_steps"] == 30
                and r["late_cpu"]["complete"]
                and r["late_cpu"]["full_width_grants"] == 30
                and r["late_cpu"]["intervening_grants"] == 0
                and str(pipe.pid) in r["late_cpu"]["task_deltas"]
                and r["late_cpu"]["observation_ns"] < r["late_cpu"]["wall_ns"]
                for r in result["rounds"]
            )
            assert len(result["pairs"]) == 2 and pipe.clears == 10
            assert all(
                len(l["decode_gather_profiles"]) == 4
                and all(
                    r["payloads_verified"] and r["file_backed"] == (name in l["files"])
                    for name, r in l["decode_gather_profiles"].items()
                )
                for l in result["loads"]
            )
            trial.run(
                here,
                out,
                common,
                None,
                None,
                None,
                fixture_model,
                {"1024": None},
                sched,
                native_step,
                old,
                panel,
            )
            assert helpers.read(out / "c4-backing.json") == result and pipe.clears == 10
        receipt = dict(
            scope="Linux CPU native protocol stand-in with real four-client loopback HTTP/SSE. The timings describe the fixture and are excluded.",
            order=[r["arm"] for r in result["rounds"]],
            loads=order,
            peak_clients=[r["peak_clients"] for r in result["rounds"]],
            full_width_grants=[
                r["full_width_continuation_steps"] for r in result["rounds"]
            ],
            exact_heads=[l["exact_heads"] for l in result["loads"]],
            one_changed_late_logit_rejected=not result["quality_preserved"],
            all_ids_matched=True,
            cold_resets=pipe.clears,
            resume_without_repeating_loads=True,
            loaded_gather_groups_verified=12,
            aligned_decode_cpu_windows=4,
            driver_sha256=helpers.sha(Path(__file__).with_name("focused_serving.py")),
        )
        helpers.save(output, receipt)
        print(json.dumps(receipt))


if __name__ == "__main__":
    exercise(*map(Path, sys.argv[1:]))
