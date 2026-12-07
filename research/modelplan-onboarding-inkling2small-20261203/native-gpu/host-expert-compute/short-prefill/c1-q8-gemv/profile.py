"""Attribute confirmed solo CUPTI intervals and price physical packed BF16 weight reads."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def bank_model(k):
    groups = k // 16
    pitch = (groups + 31) // 32 * 32 + 2

    def unique_words_per_bank(addresses):
        return max(Counter(addr % 32 for addr in set(addresses)).values())

    for group in range(groups):
        assert all(
            ((i * pitch + group) // pitch, (i * pitch + group) % pitch) == (i, group)
            for i in range(16)
        )
    original = max(
        unique_words_per_bank([g * 16 + i for g in range(start, start + 32)])
        for start in range(0, groups, 32)
        for i in range(16)
    )
    transposed = max(
        unique_words_per_bank([i * pitch + g for g in range(start, start + 32)])
        for start in range(0, groups, 32)
        for i in range(16)
    )
    scatter = max(
        unique_words_per_bank(
            [(p % 16) * pitch + p // 16 for p in range(start, start + 32)]
        )
        for start in range(0, k, 32)
    )
    assert (original, transposed, scatter) == (16, 1, 1)
    return dict(
        k=k,
        group_count=groups,
        pitch=pitch,
        stock_scalar_read_max_words_per_bank=original,
        transposed_scalar_read_max_words_per_bank=transposed,
        transposed_load_into_shared_max_words_per_bank=scatter,
        extra_shared_bytes=(pitch * 16 - k) * 4,
    )


def run():
    source = HERE / "intervals.json.gz"
    intervals = json.loads(gzip.decompress(source.read_bytes()))
    report_file = SHORT / "c1-q8-router/c1-trace.json"
    report = read(report_file)
    assert (
        report["phase"] == "complete"
        and intervals["activity_sha256"] == report["activity"]["activity_sha256"]
        and intervals["package_sha256"] == report["package_sha256"]
    )
    footprint = read(SHORT / "device-read-bandwidth/weight-footprint.json")
    packed_file = SHORT.parent / "mel-native-dense-blocks/all.json"
    assert footprint["source_sha256"]["all.json"] == digest(packed_file)
    packed = read(packed_file)["rows"]
    families = {
        "attention_inputs": [
            "attn.wq_du.weight",
            "attn.wr_du.weight",
            "attn.attn_sink_proj.weight",
            "attn.gate_attn.weight",
            "attn.wk_dv.weight",
            "attn.wv_dv.weight",
        ],
        "attention_output": ["attn.wo_ud.weight"],
        "expert_router": ["mlp.gate.weight"],
    }
    dyn = ["attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj"]
    stages = list(families) + ["vocabulary_head"]
    sizes = {}
    breakdown = {}
    for key, parts in families.items():
        sizes[key] = []
        for layer in range(48):
            prefix = f"model.llm.layers.{layer}."
            names = parts + [
                v for v in dyn if key == "attention_inputs" and prefix + v in packed
            ]
            sizes[key].append(
                sum(
                    packed[prefix + v]["data_bytes"]
                    + packed[prefix + v]["descriptor_bytes"]
                    for v in names
                )
            )
        breakdown[key] = [sum(sizes[key])] * 2
    head = footprint["emitted_logit_head"]
    breakdown["vocabulary_head"] = [head["lower_bytes"], head["upper_bytes"]]
    assert sum(r[1] for r in breakdown.values()) == round(
        footprint["dense_and_emitted_logit_head_GB"] * 1e9
    )
    groups = []
    assert len(report["activity"]["steps"]) == len(intervals["intervals"]) == 8
    for step, rows in zip(report["activity"]["steps"], intervals["intervals"]):
        time = [(b - a) / 1e6 for a, b, t in rows]
        assert len(time) == 145
        parts = {k: sum(time[i:-1:3]) for i, k in enumerate(stages[:3])}
        parts["vocabulary_head"] = time[-1]
        assert (
            abs(
                sum(parts.values())
                - sum(
                    k["milliseconds"]
                    for k in step["kernels_by_time"]
                    if "gemv_bf16_kernel" in k["kernel"]
                )
            )
            < 1e-6
        )
        groups.append(
            dict(
                case=step["case"],
                position=step["position"],
                arm=step["arm"],
                ms=parts,
                by_layer_ms={k: time[i:-1:3] for i, k in enumerate(stages[:3])},
            )
        )
    current = [s for s in groups if s["arm"] == "shortlist"]
    assert len(current) == 4
    summary = {}
    for k in stages:
        t = [v["ms"][k] for v in current]
        lo, hi = breakdown[k]
        summary[k] = dict(
            packed_bytes_low=lo,
            packed_bytes_high=hi,
            mean_ms=mean(t),
            min_ms=min(t),
            max_ms=max(t),
            effective_GB_s=[lo / 1e6 / mean(t), hi / 1e6 / mean(t)],
        )
    fixture = read(HERE / "fixtures.json")
    build = read(HERE / "build.json")
    occupancy = {}
    import re

    for k, record in build["resources"].items():
        m = re.search(r"solo_gemv_trialILi(\d+)ELi(\d+)ELi(\d+)ELb([01])ELb([01])E", k)
        if m:
            iters, rows, warps, tr, pair = map(int, m.groups())
            key = f"k{iters * 512}_r{rows}_w{warps}_transpose{tr}_pair{pair}"
            occupancy[key] = {
                key: int(value)
                for key, value in re.findall(r"\b(REG|STACK|LOCAL):(\d+)", record)
            }
    assert len(occupancy) == 12
    return dict(
        checkpoint=report["checkpoint"],
        report_sha256=digest(report_file),
        activity_sha256=intervals["activity_sha256"],
        intervals_sha256=digest(source),
        packed_scan_sha256=digest(packed_file),
        confirmed_gemv_launches=sum(len(r) for r in intervals["intervals"]),
        summary=summary,
        markers=groups,
        scalar_shared_bank_mapping=[bank_model(k) for k in (4608, 6144)],
        compile_resources=occupancy,
        layer_zero_blocks={
            suite: {
                str(tile): sum(
                    (fixture["weights"][n]["receipt"]["shape"][0] + tile - 1) // tile
                    for n in names
                )
                for tile in (32, 8, 4, 2)
            }
            for suite, names in fixture["suites"].items()
        },
        scope="Four paired solo CUPTI markers per router setting. The six grouped attention weights include the sixteen additional dynamic matrices on the eight applicable layers. Effective bandwidth divides checkpoint useful bytes by observed kernel time, excluding additional cache line traffic, cache reuse and activation reads. The scalar bank mapping is computed from addresses. Hardware replay counts and serving throughput for candidate GEMVs are unmeasured.",
    )


if __name__ == "__main__":
    (HERE / "profile.json").write_text(json.dumps(run(), indent=2) + "\n")
