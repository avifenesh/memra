"""Check the candidate loader and selected four-user protocol on the deployed runtime."""

from copy import deepcopy
from hashlib import file_digest
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(folder, package):
    spec = importlib.util.spec_from_file_location(
        "c4_placement_package", folder / "run.py"
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    with driver.runtime_for(folder, package, folder.parent) as (
        loader,
        runtime,
        identity,
    ):
        focus = loader.module("c4_placement_trial", runtime / "focused_serving.py")
        parent = read(runtime / "joint-parent.json")
        baseline = read(runtime / "parent-result.json")["arms"]["q8"]
        rules = read(runtime / "eight-projections.json")["rules"]["eight"]
        setting = focus.joint_policy(
            runtime, parent, read(runtime / "cache-build.json")
        )
        assert len(rules) == 8 and setting["arm"] == "joint_shortlist_decay"
        build = read(runtime / "cache-build.json")
        assert sha(runtime / "visit-retention.native") == build["binary_sha256"]
        if (folder / "native.patch").exists():
            assert build["parent_commit"] == parent["build"]["native_commit"]
            assert build["digests"]["native.patch"] == sha(folder / "native.patch")
        else:
            assert build == parent["build"]
        native = runtime / "visit-retention.native"
        recorded_observer = sha(runtime / "late_cpu.py")
        assert recorded_observer == sha(folder / "late_cpu.py")
        compound = read(runtime / "candidate-stage-check.json")
        verified_layouts = []
        with tempfile.TemporaryDirectory() as temp:
            for expanded in (False, True):
                view = focus.view(runtime, Path(temp), expanded)
                policy = read(view / "expert-policy.json")
                staged = read(view / "extent-stages.json")
                layout = read(view / "staged-placement.json")
                overlay = read(view / "overlay-qualified.json")
                assert sha(view / "staged-placement.json") == staged["placement_sha256"]
                assert (
                    sha(view / "trained-weights.json")
                    == staged["policy_sha256"]
                    == overlay["policy_sha256"]
                )
                assert layout["device_resident_ids"] == policy["device_resident_ids"]
                assert sha(view / "visit-retention.native") == sha(native)
                assert overlay["planes"] == overlay["count"] * 12
                allowance = (
                    layout["resident_payload"]
                    + layout["base_decode_slot_bytes"]
                    + layout["shared_top8_upload_bytes"]
                )
                assert allowance == compound["matched_base_gpu_charge_bytes"]
                verified_layouts.append(
                    dict(
                        fixed=sum(map(len, policy["device_resident_ids"])),
                        tier_slots=[
                            sum(t)
                            for t in [
                                policy["decode_cache_slots"],
                                *policy["borrowed_decode_cache_slots"],
                            ]
                        ],
                        sparse_pages=staged["page_bytes"],
                        file_experts=overlay["count"],
                        payload=overlay["payload_bytes"],
                        gpu_bytes=allowance,
                        policy_sha256=sha(view / "expert-policy.json"),
                        placement_sha256=staged["placement_sha256"],
                    )
                )
        stock, proposed = verified_layouts
        assert (
            stock["fixed"],
            proposed["fixed"],
            stock["file_experts"],
            proposed["file_experts"],
        ) == (
            6614,
            6614 - compound["extra_slots"],
            443,
            compound["file_overlay_experts"],
        )
        assert stock["sparse_pages"] == proposed["sparse_pages"] and all(
            b - a == compound["extra_slots"]
            for a, b in zip(stock["tier_slots"], proposed["tier_slots"], strict=True)
        )
        assert (stock["tier_slots"][-1], proposed["tier_slots"][-1]) == (
            426,
            426 + compound["extra_slots"],
        ) and proposed["payload"] == compound["expected_overlay_payload_bytes"]
        sink = StringIO()
        options = SimpleNamespace(stdin=sink, proc=SimpleNamespace(pid=1, stdout=None))
        client = focus.client_for(runtime, options, {}, setting)
        shapes = [
            dict(decode_sessions=[[i, 5] for i in range(4)]),
            dict(decode_sessions=[[0, 2]]),
            dict(prefill_sessions=[[1, 0, [2, 3], True]]),
            dict(memory_state=True),
        ]
        for req in shapes:
            client.stdin.write(json.dumps(req))
            wire = json.loads(sink.getvalue().splitlines()[-1])
            assert all(wire[k] == v for k, v in req.items())
            if "decode_sessions" in req:
                assert (
                    wire["joint_q8_attention"]
                    and wire["router_shortlist"]
                    and wire["expert_schedule"] == "decayed_visit_retained_wave"
                )
                assert (
                    wire["expert_wave_transfer"] == "overlap_gather_grouped_retained"
                    and not wire["segmented_uploads"]
                )
                count = len(req["decode_sessions"])
                expected = [
                    [count, r["inputs"], r["outputs"], r["method"]]
                    for r in rules
                    if r["rows"] == count
                ]
                assert wire.get("small_bf16_projections", []) == expected
            else:
                assert wire == req
        key = "joint-to-" + setting["arm"]
        prior = (
            folder.parent.parent
            / "results"
            / ("memra-mel-c4-q8-joint-shortlist-" + driver.JOINT[:16])
            / parent["directory"]
            / key
        )
        ids = baseline["rounds"][0]["generated_ids"]
        matched = []
        for index, rnd in enumerate(parent["trials"][key]["rounds"], 2):
            if rnd["arm"] != setting["arm"]:
                continue
            path = prior / f"projection-{index}-{rnd['arm']}"
            raw = read(path / "http-result.json")
            assert sha(path / "turns.jsonl") == raw["client_turns_sha256"]
            for line in (path / "turns.jsonl").read_text().splitlines():
                event = json.loads(line)
                if "session" in event:
                    raw["users"][event["session"]]["sent_s"] = event["sent"]
            lengths = dict(raw["decode_grants"][0])
            members = [
                dict(case=k, tokens=[0] * lengths[v["slot"]])
                for k, v in raw["users"].items()
            ]
            measured = focus.workload(raw, path, members, ids, joint=True)
            fields = (
                "http_result_sha256",
                "workload_sha256",
                "continuation_aggregate_tok_s",
                "continuation_median_tok_s_user",
                "ttft_p50_s",
                "late_expert_upload_bytes",
                "generated_ids",
            )
            assert all(measured[k] == rnd[k] for k in fields)
            matched.append(measured)
        q = parent["quality"][setting["arm"]]
        gold = dict(
            heads=baseline["heads"], natural_cases=baseline["answer_grades"]["cases"]
        )
        gate = focus.quality_gate(q["heads"], q["answer_grades"], matched, gold)
        assert (
            len(matched) == 2
            and gate["exact_heads"] == 28
            and gate["exact_uncertain_heads"] == 10
            and gate["preserved"]
        )
        changed = deepcopy(q["heads"])
        weak = next(
            k for k, v in gold["heads"].items() if v["control_top_probability"] <= 0.9
        )
        changed[weak]["sha256"] = "different"
        assert not focus.quality_gate(changed, q["answer_grades"], matched, gold)[
            "preserved"
        ]
        return dict(
            late_cpu_observer_sha256=recorded_observer,
            package_sha256=package,
            composed_manifest_sha256=identity,
            binary_sha256=sha(native),
            request_shapes=len(shapes),
            original_bursts=len(matched),
            baseline_rates=[s["continuation_aggregate_tok_s"] for s in matched],
            matched_client_metrics=True,
            rejected_changed_uncertain_head=True,
            layouts=verified_layouts,
        )


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), sys.argv[2])))
