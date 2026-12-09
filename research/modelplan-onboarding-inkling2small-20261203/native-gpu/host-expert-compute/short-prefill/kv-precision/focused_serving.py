"""Compare native Q8/Q8, Q5/Q4 and Q4/Q5 on the archived Mel placement."""

from contextlib import contextmanager
import os
from pathlib import Path
import signal
import time

import numpy as np

from host_budget_serving import http_burst, layout, load_model
from quality_helpers import differences, quality
from serving_helpers import read, save, sha
from visit_serving import Admission, summarize


POSITIONS = (1, 2, 6, 12, 24, 34, 64)


def grade_answers(client, sched, members, contexts, reference, panel, decode_answer, grade, save_case):
    limit = 576
    selected = sorted(reference["rows"].keys() & {m["case"] for m in members})
    selected = [name for name in selected if name.startswith("disambiguation_qa-")]
    assert len(selected) == 4
    prompts = {m["case"]: m["tokens"] for m in members}
    slots = sorted(range(len(contexts)), key=lambda ix: -contexts[ix])[:2]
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


@contextmanager
def load_mixed(cfg, loader, model, spec, price, dest, width, contexts):
    # The archived loader prices two 34-byte groups at each position. Keep its
    # context and convolution geometry, replacing only the two encoded planes.
    old = cfg.ring_price(price, contexts, width, 128)
    full_stride, ring_stride = 8 * 32 * 40, 40 * 32 * 40
    capacity = 1023 + min(width, 128)
    states = [
        n * full_stride + min(n, capacity) * ring_stride + 12976128 for n in contexts
    ]
    assert old["states"] == [
        n * 17408 + min(n, capacity) * 87040 + 12976128 for n in contexts
    ]
    physical = dict(spec, chunk=width, full_kv_bytes=cfg.CAP * full_stride,
                    window_kv_bytes=capacity * ring_stride)
    mode = (dest / "runtime/cache-format").read_text().strip()
    native_name = {"k5v4": "k5_v4_group32_f16_scale", "k4v5": "k4_v5_group32_f16_scale"}[mode]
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
                projection_workspace_bytes=price["physical_projection_bytes"], exl3_rotation_bytes=[4, 4],
                resident_expert_layers=len(spec["full_layers"]), shared_expert_upload_bytes=spec["shared_top8_upload_bytes"],
                expert_preload_bytes=spec["resident_payload"], log_scaling_n_floor=8192, expert_codebook="mul1",
            )
            difference = {k: [ready.get(k), v] for k, v in expected.items() if ready.get(k) != v}
            if difference:
                raise ValueError(f"mixed native admission differs: {difference}")
            settings = ready["exl3_settings"]
            assert ready["exl3_uses_mix_tail"] and settings["expert_pair_tile"] == 1024
            assert settings["packed_window_tile"] == 128 and settings["resident_routing"]
            proc.send_signal(signal.SIGSTOP)
            _, status = os.waitpid(proc.pid, os.WUNTRACED)
            assert os.WIFSTOPPED(status)
            model.restore_metadata(model.MODEL, model.FIXTURE, spec["shards"])
            released = model.tmpfs_used(model.MODEL) - nonweight
            assert released == metadata
            needed = spec["retained_tmpfs_pages"]["host"] - released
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
    contexts = ref["session_contexts"]
    members = [dict(m, context=c) for m, c in zip(members, contexts, strict=True)]
    ids = ref["control_ids"]
    assert len(ids) == len(members) == 8 and max(contexts) == cfg.CAP == 262144
    assert all(len(ids[m["case"]]) == 64 and m["context"] >= len(m["tokens"]) + 64 for m in members)
    width = sum(len(m["tokens"]) for m in members)
    assert width == 3023
    grants = read(here / "grant-width-schedules.json")["schedules"]["2304-fair"]
    path = out / "kv-serving.json"
    golden = out / "q8-heads.npz"
    result = read(path) if path.exists() else dict(
        package_sha256=common["package_sha256"], checkpoint=ref["checkpoint"],
        gpu=ref["gpu"], context=cfg.CAP, policy_sha256=ref["policy_sha256"],
        placement_sha256=ref["placement_sha256"], build=build, arms={},
    )
    assert result["package_sha256"] == common["package_sha256"] and result["build"] == build
    for mode in ("q8", "k5v4", "k4v5"):
        if mode in result["arms"]:
            assert golden.exists() and sha(golden) == result["arms"]["q8"]["golden_sha256"]
            continue
        dest = out / f"{mode}-{time.time_ns()}"
        dest.mkdir()
        result.update(phase="loading", active=mode, directory=dest.name)
        save(path, result)
        with layout(here, dest, "control", engine, loader, model, "host-budget-long") as (spec, _):
            (dest / "runtime/cache-format").write_text(mode)
            launch = load_model if mode == "q8" else load_mixed
            with launch(cfg, loader, model, spec, prices[str(width)], dest, width, contexts) as proc:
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
                    hashes = {key: val["sha256"] for key, val in differences(heads, heads).items()}
                    assert set(hashes) == set(ref["head_sha256"]) and len(hashes) == 56
                    result["archived_q8_head_mismatches"] = sorted(
                        key for key, digest in hashes.items() if digest != ref["head_sha256"][key])
                    with golden.with_suffix(".pending").open("wb") as handle:
                        np.savez(handle, **heads)
                    golden.with_suffix(".pending").replace(golden)
                with np.load(golden, allow_pickle=False) as control:
                    deltas = differences(control, heads)
                    for name in deltas:
                        logits = control[name].astype("f8")
                        deltas[name]["control_top_probability"] = float(1 / np.exp(logits - logits.max()).sum())
                assert len(deltas) == 56
                result["phase"] = "serving"
                result["active_quality"] = dict(positions=POSITIONS, heads=deltas)
                save(path, result)

                def retire():
                    for slot in range(len(members)):
                        sched.reset(client, slot)

                def burst(label):
                    retire()
                    return http_burst(here, dest / label, dict(arm=mode, profile_gather=True),
                                      sched, client, step, members, ids, 2304, 64)

                warm = burst("warm")
                if mode == "q8":
                    result["archived_q8_greedy_ids_reproduced"] = warm["all_ids_match_control"]
                rounds = []
                for number in range(2):
                    row = burst(f"timed-{number}")
                    summary = summarize(row, members, output_tokens=64, prefix_tokens=34)
                    assert summary["peak_clients"] == 8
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
                    rounds.append(summary)
                retire()
                result["phase"] = "grading"
                save(path, result)
                reference = read(here / "trajectories.json")
                assert sha(here / "trajectories.json") == "34ec81bfb2e3bb55a4ecdd0febaae6062654783e4edd64cca63c18f9122ca18b"
                from hard_eval import grader
                from native_campaign import visible
                from tokenizers import Tokenizer
                tokenizer_file = model.FIXTURE / "tokenizer.json"
                assert sha(tokenizer_file) == reference["tokenizer_sha256"]
                tokenizer = Tokenizer.from_file(str(tokenizer_file))
                grade = grader({"grader_sha256": "4b4f06e5babb015de2ba639bae995a5526182ffb5b5890af54dfcf038580eb34"})
                panel = read(model.ROOT / "results/native-inputs/bbeh36.json")
                grades = grade_answers(client, sched, members, contexts, reference, panel,
                                       lambda ids: visible(ids, tokenizer), grade,
                                       lambda rows: save(dest / "answer-grades.json", rows))
                retire()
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
    result.update(phase="complete")
    save(path, result)
