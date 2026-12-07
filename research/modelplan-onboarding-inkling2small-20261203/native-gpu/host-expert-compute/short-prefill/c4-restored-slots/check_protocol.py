"""Verify the restored expert policy and timing protocol on the real loopback Layby bridge."""

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


def check(short, bench, base, shard, policy_dir, evidence, output):
    sys.path.insert(0, str(shard))
    spec = importlib.util.spec_from_file_location("shard_fixture", shard / "check_protocol.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    driver = Path(__file__).with_name("focused_serving.py")

    def extension(here, out, common, pipe, sched, step, old, members, heads, ready, _):
        helpers = sys.modules["serving_helpers"]
        actual = fixture.load("restored_trial", driver)
        physical = helpers.read(policy_dir / "placement.json")
        rules = helpers.read(policy_dir / "policy.json")
        budget = helpers.read(evidence / "budget.json")
        shutil.copyfile(evidence / "policy.json", here / "restored-policy.json")
        shutil.copyfile(evidence / "budget.json", here / "restored-budget.json")
        original = helpers.read(here / "parent-result.json")
        ready.update(
            decode_cache_bytes=physical["base_decode_slot_bytes"],
            full_kv_bytes=3758096384,
            window_kv_bytes=82503680,
        )
        original["arms"]["k8v5"]["ready"] = ready
        original["policy_sha256"] = budget["policy_sha256"]
        original["checkpoint"] = budget["checkpoint"]
        helpers.save(here / "parent-result.json", original)

        @contextmanager
        def layout(here, dest, arm, *unused):
            runtime = dest / "runtime"
            runtime.mkdir()
            (runtime / "policy.json").symlink_to(policy_dir / "policy.json")
            yield physical, rules

        @contextmanager
        def native(cfg, loader, model, physical, price, dest, width, contexts):
            assert helpers.sha(dest / "runtime/policy.json") == budget["candidate_policy_sha256"]
            assert helpers.sha(policy_dir / "policy.json") == budget["policy_sha256"]
            assert physical["budget"] == budget["native_expert_budget_bytes"]
            helpers.save(
                dest / "ready.json",
                dict(ready=dict(ready, decode_cache_bytes=physical["base_decode_slot_bytes"])),
            )
            yield pipe

        def quality(*unused, **kwargs):
            result = {k: v.copy() for k, v in heads.items()}
            if perturb:
                result["1-64"][0] += 0.25
            return result, []

        def wire(raw):
            request = json.loads(raw)
            if request.get("memory_state"):
                charge = budget["fresh_monotonic_context"]["restored_k8v5"]["820"]["borrowed_bytes"] - (
                    2097152 if perturb else 0
                )
                pipe.reply = dict(
                    event="memory_state",
                    borrowed_decode_bytes=charge,
                    decode_cache_bytes=ready["decode_cache_bytes"]
                    + budget["added_base_payload_bytes"]
                    + charge,
                )
            else:
                write(raw)

        write = pipe.write
        with (
            patch.object(pipe, "write", wire),
            patch.object(actual, "layout", layout),
            patch.object(actual, "load_mixed", native),
            patch.object(actual, "quality", quality),
            patch.object(actual, "observe_workers", lambda *_: lambda f, x: (f(x), {"fixture": True})),
        ):
            for perturb in (False, True):
                actual.run(here, out, common, None, None, None, None, {"1024": {}}, sched, step, old, members)
                report = helpers.read(out / "c4-restored.json")
                assert report["quality_preserved"] == report["verified_top_tier"] == (not perturb)
                assert report["exact_heads"] == (27 if perturb else 28)
                assert len(report["rounds"]) == 2 and all(
                    r["matched_ids"] and r["full_width_continuation_steps"] == 30 for r in report["rounds"]
                )
        helpers.save(
            output,
            dict(
                scope="Real four-client loopback HTTP/SSE with fixture memory and logits",
                native_policy_sha256=budget["candidate_policy_sha256"],
                driver_sha256=helpers.sha(driver),
                timed_rounds=4,
                full_width_late_steps_each=30,
                detected_one_wrong_logit=True,
                detected_short_tier=True,
            ),
        )

    fixture.exercise(short, bench, base, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
