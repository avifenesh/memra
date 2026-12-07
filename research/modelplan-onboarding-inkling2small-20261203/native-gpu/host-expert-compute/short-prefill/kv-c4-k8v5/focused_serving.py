"""Measure four concurrent Layby clients on the fixed Mel placement at K8/V8 and K8/V5."""

from contextlib import contextmanager, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import signal
import time

import numpy as np

from host_budget_serving import http_burst, layout
from gather_affinity import observe_workers
from placement_trial import snapshot
from quality_helpers import differences, quality
from serving_helpers import read, save, sha
from visit_serving import Admission, summarize


POSITIONS = (1, 2, 6, 12, 24, 34, 64)


def verified_module(name, path, expected):
    assert sha(path) == expected
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grade_answers(client, sched, members, contexts, reference, panel, decode_answer, grade, save_case):
    limit = 576
    selected = sorted(reference["rows"].keys() & {m["case"] for m in members})
    selected = [name for name in selected if name.startswith("disambiguation_qa-")]
    assert len(selected) == 4
    prompts = {m["case"]: m["tokens"] for m in members}
    slots = list(range(len(contexts)))
    assert min(contexts[s] for s in slots) >= max(len(prompts[n]) for n in selected) + limit
    role = reference["role_ids"]
    eos = role["<|content_model_end_sampling|>"]
    for name in selected:
        case, archived = panel[name], reference["rows"][name]
        assert (case["tokens"], case["target"], case["rendered_sha256"], case["user_sha256"]) == (
            prompts[name], archived["target"], archived["rendered_sha256"], archived["prompt_sha256"])
    grades = {}
    for start in range(0, len(selected), len(slots)):
        names = dict(zip(slots, selected[start:start + len(slots)], strict=True))
        for slot in slots:
            sched.reset(client, slot)
        first = sched.prefill(client, [[s, 0, prompts[n], True] for s, n in names.items()])
        outputs = {s: [t] for s, t in zip(slots, first["tokens"], strict=True)}
        for _ in range(1, limit):
            live = [s for s in slots if outputs[s][-1] != eos]
            if not live:
                break
            step = sched.event(client, decode_sessions=[[s, outputs[s][-1]] for s in live],
                               segmented_uploads=False)
            assert step["event"] == "decoded_sessions"
            for s, t in zip(live, step["tokens"], strict=True):
                outputs[s].append(t)
        for slot, name in names.items():
            tokens = outputs[slot]
            decision = reference["rows"][name]
            expected = decision["target"]
            answer = decode_answer(tokens)
            hosted = decision["openrouter"]
            assert hosted["correct"] == bool(grade(hosted["answer"], expected))
            grades[name] = dict(target=expected, answer=answer, correct=bool(answer and grade(answer, expected)),
                                stop="eos" if tokens[-1] == eos else "length", generated_ids=tokens,
                                hosted_answer=hosted["answer"], hosted_correct=hosted["correct"],
                                hosted_row_sha256=hosted["row_sha256"])
        save_case(grades)
    return dict(cases=grades, max_new_tokens=limit, correct=sum(r["correct"] for r in grades.values()),
                hosted_correct=sum(r["hosted_correct"] for r in grades.values()),
                capped=sum(r["stop"] == "length" for r in grades.values()))


def natural_grades(here, dest, model, protocol, client, sched, members, contexts):
    from tokenizers import Tokenizer
    from serving_helpers import ROOT
    reference = read(here / "trajectories.json")
    assert sha(here / "trajectories.json") == "34ec81bfb2e3bb55a4ecdd0febaae6062654783e4edd64cca63c18f9122ca18b"
    with redirect_stdout(io.StringIO()):
        grade = verified_module("bbeh_evaluate", ROOT / "bbeh/evaluate.py",
                                protocol["grader_sha256"]).evaluate_correctness
    visible = verified_module("inkling_visible", ROOT / "engine/native_campaign.py",
                              protocol["visible_module_sha256"]).visible
    tokenizer_file = model.FIXTURE / "tokenizer.json"
    assert sha(tokenizer_file) == reference["tokenizer_sha256"]
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    panel = read(ROOT / "results/native-inputs/bbeh36.json")
    return grade_answers(client, sched, members, contexts, reference, panel,
                         lambda ids: visible(ids, tokenizer), grade,
                         lambda rows: save(dest / "answer-grades.json", rows))


def rotation_workspace(width):
    """Mirror ExpertMixTail for the pinned Mel checkpoint and 1024-pair tile."""
    if width < 2:
        raise ValueError("the paired serving trial requires at least two workspace rows")
    hidden, intermediate, top_k = 4608, 2304, 8
    pairs = min(width * top_k, 1024)
    rotation_words = pairs * hidden
    shared = 3 * pairs * intermediate + 2 * rotation_words <= 2 * width * hidden
    # This checkpoint has no EXL3 dense projections. CUDA keeps one f32 per
    # separate rotation allocation when expert rotations fit in the mix planes.
    rotation_bytes = 4 if shared else 4 * rotation_words
    return shared, [rotation_bytes, rotation_bytes]


@contextmanager
def load_mixed(cfg, loader, model, spec, price, dest, width, contexts):
    # The archived loader prices two 34-byte groups at each position. Keep its
    # context and convolution geometry, replacing only the two encoded planes.
    old = cfg.ring_price(price, contexts, width, 128)
    mode = (dest / "runtime/cache-format").read_text().strip()
    native_name, pair_bytes = {
        "q8": ("q8_group32_f16_scale", 34 + 34),
        "k8v5": ("k8_v5_group32_f16_scale", 34 + 22),
    }[mode]
    full_stride, ring_stride = 8 * 32 * pair_bytes, 40 * 32 * pair_bytes
    capacity = 1023 + min(width, 128)
    states = [
        n * full_stride + min(n, capacity) * ring_stride + 12976128 for n in contexts
    ]
    assert old["states"] == [
        n * 17408 + min(n, capacity) * 87040 + 12976128 for n in contexts
    ]
    physical = dict(spec, chunk=width, full_kv_bytes=cfg.CAP * full_stride,
                    window_kv_bytes=capacity * ring_stride)
    if mode == "q8":
        assert states == old["states"] and physical["window_kv_bytes"] == old["ring_bytes"]
        assert physical["full_kv_bytes"] == spec["full_kv_bytes"]
    shared_tail, rotation_bytes = rotation_workspace(width)
    model.MODEL = Path("/tmp") / (dest.name + "-weights")
    with model.mounted(physical) as (nonweight, metadata):
        def fill(wave):
            return model.fill_wave(model.BASE, model.MODEL, physical, wave,
                                   lambda event: save(dest / f"{wave}-transfer.json", event), nonweight)

        device = fill("device")
        with loader.serve_model(model, dest / "runtime/inkling2-exl3", cfg.CAP, physical,
                                "panel", output=dest, session_contexts=contexts) as proc:
            ready = model.check_event(proc, "ready")
            expected = dict(
                context=cfg.CAP, chunk=width, fixed_experts=sum(map(len, spec["device_resident_ids"])),
                attention_score_rows=1, full_kv_format=native_name,
                window_kv_format=native_name, full_kv_bytes=physical["full_kv_bytes"],
                window_kv_bytes=physical["window_kv_bytes"], session_contexts=contexts,
                session_state_bytes=states, normalization_workspace_bytes=price["normalization_workspace_bytes"],
                projection_workspace_bytes=price["physical_projection_bytes"], exl3_rotation_bytes=rotation_bytes,
                exl3_uses_mix_tail=shared_tail,
                resident_expert_layers=len(spec["full_layers"]), shared_expert_upload_bytes=spec["shared_top8_upload_bytes"],
                expert_preload_bytes=spec["resident_payload"], log_scaling_n_floor=8192, expert_codebook="mul1",
            )
            difference = {k: [ready.get(k), v] for k, v in expected.items() if ready.get(k) != v}
            if difference:
                raise ValueError(f"{mode} native admission differs at width {width}: {difference}")
            settings = ready["exl3_settings"]
            assert settings["expert_pair_tile"] == 1024
            assert settings["packed_window_tile"] == 128 and settings["resident_routing"]
            if mode == "q8":
                snapshot = model.handoff(cfg.CAP, proc, ready, physical, device, nonweight, metadata, dest)
                save(dest / "ready.json", snapshot)
                proc.send_signal(signal.SIGCONT)
                yield proc
                return
            proc.send_signal(signal.SIGSTOP)
            _, status = os.waitpid(proc.pid, os.WUNTRACED)
            assert os.WIFSTOPPED(status)
            model.restore_metadata(model.MODEL, model.FIXTURE, physical["shards"])
            released = model.tmpfs_used(model.MODEL) - nonweight
            assert released == metadata
            needed = physical["retained_tmpfs_pages"]["host"] - released
            for _ in range(5):
                if needed <= model.memory(proc.pid)["MemAvailable"]:
                    break
                time.sleep(2)
            if needed > model.memory(proc.pid)["MemAvailable"]:
                raise MemoryError("physical host staging exceeds available RAM")
            host = fill("host")
            actual = model.memory(proc.pid)
            assert set(host["objects"]) | set(device["objects"]) == {row["file"] for row in spec["shards"]}
            assert actual["SwapTotal"] == 0
            save(dest / "ready.json", dict(ready=ready, after_verified_host_load=actual))
            proc.send_signal(signal.SIGCONT)
            yield proc


def run(here, out, common, engine, cfg, loader, model, prices, sched, step, old, members):
    ref = read(here / "serving-reference.json")
    build = read(here / "cache-build.json")
    assert sha(here / "visit-retention.native") == build["binary_sha256"]
    assert {m["case"]: m["token_sha256"] for m in members} == ref["prompt_hashes"]
    assert common["gpu"] == ref["gpu"] and common["checkpoint"] == ref["checkpoint"]
    assert read(here / "control-qualification.json")["policy_sha256"] == ref["policy_sha256"]
    protocol = read(here / "armed.json")
    from scheduled_serving import verified_grants
    verified_grants(here, members, 2304, joint=True)
    indexed = {m["case"]: m for m in members}
    contexts = protocol["session_contexts"]
    members = [dict(indexed[name], context=cap) for name, cap in zip(protocol["cases"], contexts, strict=True)]
    ids = {m["case"]: ref["control_ids"][m["case"]] for m in members}
    assert len(ids) == len(members) == protocol["concurrency"] == 4 and max(contexts) == cfg.CAP == 262144
    assert all(len(ids[m["case"]]) == 64 and m["context"] >= len(m["tokens"]) + 64 for m in members)
    width = protocol["workspace_rows"]
    prompt_tokens = sum(len(m["tokens"]) for m in members)
    assert prompt_tokens == protocol["prompt_tokens"] <= width
    grants = [[[slot, 0, len(m["tokens"])] for slot, m in enumerate(members)]]
    path = out / "kv-serving.json"
    golden = out / "q8-heads.npz"
    result = read(path) if path.exists() else dict(
        package_sha256=common["package_sha256"], checkpoint=ref["checkpoint"],
        gpu=ref["gpu"], context=cfg.CAP, policy_sha256=ref["policy_sha256"],
        placement_sha256=ref["placement_sha256"], build=build, concurrency=len(members),
        protocol_sha256=sha(here / "armed.json"), cases=protocol["cases"], session_contexts=contexts,
        workspace_rows=width, prompt_tokens=prompt_tokens, arms={},
    )
    assert result["package_sha256"] == common["package_sha256"] and result["build"] == build
    parent = None
    modes = ("q8", "k8v5")
    if (here / "fold-reference.json").is_file():
        from serving_helpers import ROOT
        from fold_comparison import archived_reference, compare
        parent, golden = archived_reference(ROOT, read(here / "fold-reference.json"), result)
        result["archived_reference_package_sha256"] = parent["package_sha256"]
        result["c4_q8_greedy_ids"] = parent["c4_q8_greedy_ids"]
        modes = ("k8v5",)
    for mode in modes:
        if mode in result["arms"]:
            assert golden.exists() and sha(golden) == result["arms"][mode]["golden_sha256"]
            continue
        dest = out / f"{mode}-{time.time_ns()}"
        dest.mkdir()
        result.update(phase="loading", active=mode, directory=dest.name)
        save(path, result)
        with layout(here, dest, "control", engine, loader, model, "host-budget-long") as (spec, _):
            (dest / "runtime/cache-format").write_text(mode)
            with load_mixed(cfg, loader, model, spec, prices[str(width)], dest, width, contexts) as proc:
                assert sha(Path("/proc") / str(proc.pid) / "exe") == build["binary_sha256"]
                ready = read(dest / "ready.json")["ready"]
                assert ready["exl3_settings"]["on_demand_full_kv"] and ready["fixed_experts"] == ref["fixed_experts"]
                assert sorted(r["file"] for r in read(dest / "weight-backing.json")["bindings"]) == ref["backing"]
                client = Admission(old.Options(proc, 64, "overlap_gather", True, 0),
                                   "visit_retained_wave", segmented_uploads=False)
                result["phase"] = "quality"
                save(path, result)
                heads, _ = quality(client, sched, members, grants, ids, positions=POSITIONS)
                if mode == "q8":
                    assert len(heads) == len(members) * len(POSITIONS)
                    with golden.with_suffix(".pending").open("wb") as handle:
                        np.savez(handle, **heads)
                    golden.with_suffix(".pending").replace(golden)
                with np.load(golden, allow_pickle=False) as control:
                    deltas = differences(control, heads)
                    for name in deltas:
                        logits = control[name].astype("f8")
                        deltas[name]["control_top_probability"] = float(1 / np.exp(logits - logits.max()).sum())
                assert len(deltas) == len(members) * len(POSITIONS)
                result["phase"] = "serving"
                result["active_quality"] = dict(positions=POSITIONS, heads=deltas)
                save(path, result)

                def retire():
                    for slot in range(len(members)):
                        sched.reset(client, slot)

                def burst(label, compare_ids, observer=None):
                    retire()
                    return http_burst(here, dest / label, dict(arm=mode, profile_gather=True),
                                      sched, client, step, members, compare_ids, width, 64,
                                      observe_prompt=observer)

                warm = burst("warm", ids)
                if mode == "q8":
                    result["archived_q8_greedy_ids_reproduced"] = warm["all_ids_match_control"]
                    result["c4_q8_greedy_ids"] = {name: user["ids"] for name, user in warm["users"].items()}
                observer = observe_workers(proc.pid, snapshot(proc.pid))
                rounds = []
                for number in range(2):
                    row = burst(f"timed-{number}", result["c4_q8_greedy_ids"], observer)
                    summary = summarize(row, members, output_tokens=64, prefix_tokens=34)
                    assert row["physical_slots"] == summary["peak_clients"] == len(members)
                    assert summary["full_width_continuation_steps"] > 0
                    summary["prompt_profile"] = [
                        dict(rows=sum(length for _, _, length in grant["spans"]),
                             counters=grant["native_counters"], cpu=grant["native_process_profile"])
                        for grant in row["grants"]
                    ]
                    summary["decode_profile"] = [
                        dict(positions=batch, roundtrip_ms=step_row["native_roundtrip_ms"],
                             counters=step_row["counts"])
                        for batch, step_row in zip(row["decode_grants"], row["decode_steps"], strict=True)
                    ]
                    summary["generated_ids"] = {case: user["ids"] for case, user in row["users"].items()}
                    if parent is not None:
                        summary["http_result_sha256"] = sha(dest / f"timed-{number}/http-result.json")
                        summary["workload_sha256"] = sha(dest / f"timed-{number}/http-workload.json")
                    rounds.append(summary)
                    if parent is not None:
                        result["timed_rounds"] = rounds
                        save(path, result)
                retire()
                result["phase"] = "grading"
                save(path, result)
                grades = natural_grades(here, dest, model, protocol, client, sched, members, contexts)
                retire()
                if (here / "projection-plan.json").is_file():
                    from projection_trial import measure_projections
                    plan = read(here / "projection-plan.json")
                    assert mode == "k8v5" and plan["parent_package_sha256"] == parent["package_sha256"]
                    assert plan["checkpoint"] == ref["checkpoint"]
                    selected = Admission(old.Options(proc, 64, "overlap_gather", True, 0),
                                         "visit_retained_wave", segmented_uploads=False, projection_rules=plan["rules"])

                    def publish_projection(trial):
                        result.update(phase="projections", projection_trial=trial)
                        save(path, result)

                    def candidate_heads():
                        return quality(selected, sched, members, grants, ids, positions=POSITIONS)[0]

                    def candidate_grades():
                        return natural_grades(here, dest / "projection-grading", model, protocol,
                                              selected, sched, members, contexts)

                    (dest / "projection-grading").mkdir()
                    measure_projections(here, dest, proc, sched, step, members, rounds[0]["generated_ids"], width,
                                        {"default": client, "selected": selected}, heads, grades, observer,
                                        candidate_heads, candidate_grades, publish_projection)
                uncertain = [d for d in deltas.values() if d["control_top_probability"] <= 0.90]
                result["arms"][mode] = dict(
                    ready=ready, rounds=rounds, heads=deltas, golden_sha256=sha(golden),
                    mean_kl=float(np.mean([d["kl_reference_to_arm"] for d in deltas.values()])),
                    argmax_matches=sum(d["argmax_equal"] for d in deltas.values()),
                    non_saturated_heads=len(uncertain),
                    non_saturated_kl=float(np.mean([d["kl_reference_to_arm"] for d in uncertain])) if uncertain else None,
                    answer_grades=grades,
                )
                save(path, result)
    result.pop("active_quality", None)
    if parent is not None:
        result["fold_comparison"] = compare(parent, result)
        result.pop("timed_rounds", None)
    result.update(phase="complete")
    save(path, result)
