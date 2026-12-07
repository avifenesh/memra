"""Compare the full Q5 fold executable with the measured four-user parent."""

import hashlib
import json

from grant_profiles import paired


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archived_reference(root, reference, candidate):
    parent_id = reference["package_sha256"]
    assert len(parent_id) == 64 and all(c in "0123456789abcdef" for c in parent_id)
    directory = root / "results" / ("memra-mel-kv-c4-k8v5-" + parent_id[:16])
    receipt = directory / "kv-serving.json"
    assert digest(receipt) == reference["receipt_sha256"]
    parent = json.loads(receipt.read_bytes())
    assert parent["phase"] == "complete" and parent["package_sha256"] == parent_id
    assert candidate["build"]["parent_package_sha256"] == parent_id
    assert candidate["build"]["native_commit"] == parent["build"]["native_commit"]
    assert candidate["build"]["binary_sha256"] != parent["build"]["binary_sha256"]
    for key in (
        "checkpoint",
        "gpu",
        "context",
        "policy_sha256",
        "placement_sha256",
        "protocol_sha256",
        "cases",
        "concurrency",
        "session_contexts",
        "workspace_rows",
        "prompt_tokens",
    ):
        assert parent[key] == candidate[key], key
    golden = directory / "q8-heads.npz"
    assert digest(golden) == parent["arms"]["q8"]["golden_sha256"] == reference["q8_golden_sha256"]
    return parent, golden


def compare(parent, candidate):
    old = parent["arms"]["k8v5"]
    new = candidate["arms"]["k8v5"]
    fields = (
        "full_kv_format",
        "window_kv_format",
        "session_contexts",
        "session_state_bytes",
        "decode_cache_bytes",
        "fixed_experts",
        "expert_preload_bytes",
        "full_kv_bytes",
        "window_kv_bytes",
        "expert_codebook",
        "log_scaling_n_floor",
        "exl3_settings",
    )
    for field in fields:
        assert new["ready"][field] == old["ready"][field], field
    before, after = old["heads"], new["heads"]
    assert len(before) == 28 and before.keys() == after.keys()
    changed = sorted(k for k in before if before[k]["sha256"] != after[k]["sha256"])
    uncertain = [k for k, v in before.items() if v["control_top_probability"] <= 0.90]
    old_grades = old["answer_grades"]["cases"]
    new_grades = new["answer_grades"]["cases"]
    assert len(old_grades) == 4 and old_grades.keys() == new_grades.keys()
    answer_paths = {case: new_grades[case] == previous for case, previous in old_grades.items()}
    assert len(old["rounds"]) == len(new["rounds"]) == 2
    rounds = []
    for previous, current in zip(old["rounds"], new["rounds"], strict=True):
        assert current["peak_clients"] == previous["peak_clients"] == 4
        comparison = paired(previous, current)
        comparison["ttft_saved_s"] = previous["ttft_p50_s"] - current["ttft_p50_s"]
        comparison["aggregate_decode_speedup"] = (
            current["continuation_aggregate_tok_s"] / previous["continuation_aggregate_tok_s"]
        )
        comparison["end_to_end_speedup"] = (
            current["end_to_end_aggregate_tok_s"] / previous["end_to_end_aggregate_tok_s"]
        )
        rounds.append(comparison)
    return dict(
        parent_package_sha256=parent["package_sha256"],
        parent_binary_sha256=parent["build"]["binary_sha256"],
        candidate_binary_sha256=candidate["build"]["binary_sha256"],
        changed_fp32_heads=changed,
        exact_heads=28 - len(changed),
        low_confidence_heads=len(uncertain),
        low_confidence_exact_heads=sum(k not in changed for k in uncertain),
        identical_natural_answer_paths=answer_paths,
        rounds=rounds,
        measured_quality_preserved=not changed
        and all(answer_paths.values())
        and all(r["same_tokens"] for r in rounds),
        scope="Separate model loads on the same GPU. Per-grant comparisons match generated tokens, physical slot order and nine native counters.",
    )
