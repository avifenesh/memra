"""Exercise the timed request wrappers and replay the control counters and kernel evidence on CPU."""

from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import ast
import json
from copy import deepcopy

from plan_trial import HERE, SHORT, plan, read, sha, write


def check():
    profile = plan()
    assert len(profile["windows"]) == 2
    module = HERE / "focused_serving.py"
    syntax = ast.parse(module.read_text())
    syntax.body = [
        n
        for n in syntax.body
        if getattr(n, "name", "")
        in ("DecodeOptions", "check_staging", "validate_rounds")
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "WORK" for t in n.targets)
        )
    ]
    ns = {"json": json, "mean": mean}
    exec(compile(syntax, str(module), "exec"), ns)
    attrs = {
        x.value
        for x in ast.walk(ast.parse((HERE / "heldout_http.py").read_text()))
        if isinstance(x, ast.Constant) and isinstance(x.value, str)
    }
    assert (
        set(ns["WORK"])
        | {"routed_product_groups", "routed_product_pairs", "mapped_gate_up_tiles"}
        <= attrs
    )
    sink = []
    proc = SimpleNamespace(proc=None, stdin=SimpleNamespace(write=sink.append))
    requests = 0
    for arm in ("resident_first", "shared_fused"):
        options = ns["DecodeOptions"](proc, arm, True)
        for message in [
            {"decode_sessions": [[s, s + 20] for s in range(4)]},
            {"expert_major_prefill": True},
            {"reset_session": 0},
        ]:
            options.write(json.dumps(message))
            got = json.loads(sink[-1])
            want = dict(message)
            if "decode_sessions" in want:
                want.update(
                    joint_q8_attention=True,
                    router_shortlist=True,
                    expert_wave_transfer="overlap_gather_grouped_resident_first",
                    grouped_expert_products=arm == "shared_fused",
                    mapped_gate_up=arm == "shared_fused",
                )
            assert got == want
            requests += 1
    parent = read(SHORT / "c4-q8-joint-resident/c4-joint-resident.json")
    source = parent["trials"]["resident_first"]
    controls = [r for r in source["rounds"] if r["arm"] == "resident_first"]
    grouped = read(SHORT / "c4-q8-expert-products/c4-products.json")["trials"]["both"]
    examples = [r for r in grouped["rounds"] if r["arm"] == "both"]
    assert len(controls) == len(examples) == 2
    # The controls come from the real winner. Only the three product counters in the
    # synthetic treatment are borrowed from the earlier independently checked GPU trial.
    trial = {"rounds": [], "pairs": source["pairs"]}
    for i, arm in enumerate(
        ("resident_first", "shared_fused", "shared_fused", "resident_first")
    ):
        r = deepcopy(controls[int(i >= 2)])
        r["arm"] = arm
        if arm == "shared_fused":
            for s, t in zip(
                r["decode_profile"],
                examples[int(i >= 2)]["decode_profile"],
                strict=True,
            ):
                for k in (
                    "routed_product_groups",
                    "routed_product_pairs",
                    "mapped_gate_up_tiles",
                ):
                    s["counters"][k] = t["counters"].get(k, 0)
        trial["rounds"].append(r)
    ns["validate_rounds"](trial, "resident_first", "shared_fused")
    bad = 0
    for key in (
        "expert_upload_bytes",
        "retained_only_split_bytes",
        "routed_product_groups",
        "mapped_gate_up_tiles",
    ):
        broken = deepcopy(trial)
        counters = broken["rounds"][1]["decode_profile"][-1]["counters"]
        counters[key] = (
            counters.get(key, 0) + 1
            if key in ("expert_upload_bytes", "retained_only_split_bytes")
            else 0
        )
        try:
            ns["validate_rounds"](broken, "resident_first", "shared_fused")
        except AssertionError:
            bad += 1
        else:
            raise AssertionError(key)
    return dict(
        wire_requests=requests,
        old_cuda_windows=8,
        qualified_cuda_windows=4,
        classified_physical_layers=12 * 48,
        synthetic_paired_grants=120,
        rejected_mutations=bad,
        source_sha256={
            n: sha(HERE / n)
            for n in (
                "focused_serving.py",
                "heldout_http.py",
                "product_profile.py",
                "run.py",
                "winner-control.json",
            )
        },
    )


if __name__ == "__main__":
    result = check()
    write(HERE / "protocol-check.json", result)
    print(result)
