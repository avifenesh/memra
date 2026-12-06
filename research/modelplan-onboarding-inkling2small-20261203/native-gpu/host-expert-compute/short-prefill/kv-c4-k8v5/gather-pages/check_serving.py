"""Exercise the blocked-copy wire options and acceptance checks through Layby HTTP."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check(short, bench, c4, shard, assets, output):
    sys.path.insert(0, str(shard))
    fixture = load("backing_fixture", shard / "check_protocol.py")

    def extension(here, dest, common, pipe, sched, step, old, panel, heads, ready, output):
        helpers = sys.modules["serving_helpers"]
        host = sys.modules["host_budget_serving"]
        http = load("heldout_http", assets / "heldout_http.py")
        load("visit_serving", assets / "visit_serving.py")
        study = load("copy_loop", assets / "copy_loop.py")
        protocol = helpers.read(here / "armed.json")
        cases = {m["case"]: m for m in panel}
        members = [dict(cases[name], context=limit)
                   for name, limit in zip(protocol["cases"], protocol["session_contexts"], strict=True)]
        baseline = helpers.read(here / "parent-result.json")["arms"]["k8v5"]
        ids = baseline["rounds"][0]["generated_ids"]
        grants = [[[slot, 0, len(m["tokens"])] for slot, m in enumerate(members)]]
        seen = {}
        prior_write = pipe.write
        changed = []

        def wire(raw):
            prior_write(raw)
            request = json.loads(raw)
            if request.get("decode_sessions"):
                kind = "decode"
            elif request.get("expert_major_prefill"):
                kind = "prefill"
            else:
                return
            mode = request["expert_wave_transfer"]
            seen.setdefault(pipe.clears, {}).setdefault(kind, set()).add(mode)
            if (pipe.clears == 7 and kind == "decode" and not changed
                    and len(request["decode_sessions"]) == 4
                    and all(pipe.positions[s] >= len(members[case_id]["tokens"]) + 40
                            for s, case_id in request["decode_sessions"])):
                pipe.reply["counters"]["gathered_upload_bytes"] += 64
                changed.append(True)

        def quality(client, *args, **kwargs):
            values = {k: v.copy() for k, v in heads.items()}
            if client.decode_transfer == study.MODES["block256"]:
                values["1-64"][0] += 0.25
            return values, []

        progress = []
        result = {}

        def publish(value):
            result.update(value)
            progress.append((value["phase"], len(value["rounds"])))

        with patch.object(host, "heldout_http", http), patch.object(pipe, "write", wire), patch.object(study, "quality", quality):
            study.measure(here, dest, pipe, old, sched, step, members, ids, ids, grants,
                          protocol["workspace_rows"], baseline, lambda f, spans: (f(spans), {"fixture": True}), publish)
        assert pipe.clears == 8 and changed == [True], (pipe.clears, changed, seen)
        arms = ["baseline", "block256", "baseline", "block256", "block256", "baseline"]
        for sequence, arm in enumerate(arms, 3):
            assert seen[sequence] == {"prefill": {study.MODES[arm]}, "decode": {study.MODES[arm]}}
        assert result["phase"] == "complete" and result["baseline_reproduced"] and result["exact_logits"] == 27
        assert result["full_width"] and not result["quality_preserved"]
        assert all(r["peak_clients"] == 4 and r["matched_ids"] for r in result["rounds"])
        assert [p["matched_transfer_work"] for p in result["pairs"]] == [True, False]
        assert {n for phase, n in progress if phase == "timing"} == {0, 1, 2, 3, 4}
        receipt = {"scope": "real loopback Layby HTTP/SSE with deterministic native and quality fixtures",
                   "driver_sha256": helpers.sha(assets / "copy_loop.py"),
                   "test_sha256": helpers.sha(Path(__file__)), "cold_resets": pipe.clears,
                   "prompt_and_decode_wire_modes_verified": arms, "peak_clients_per_measured_burst": [4] * 4,
                   "ids_matched_per_burst": 4 * 64, "full_width_late_steps_per_burst": 30,
                   "changed_late_logit_detected": True, "changed_late_transfer_detected": True,
                   "matched_transfer_work": [True, False], "per_burst_progress_published": True}
        helpers.save(output, receipt)
        print(json.dumps(receipt))

    fixture.exercise(short, bench, c4, output, extension=extension)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
