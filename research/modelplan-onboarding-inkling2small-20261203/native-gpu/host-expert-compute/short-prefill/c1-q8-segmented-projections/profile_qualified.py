"""Price the qualified solo serving configuration at its actual per-layer transfer and kernel times."""

from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sys.path.insert(0, str(SHORT / "c1-q8-expert-residency"))
from service_limits import budget

sys.path.insert(0, str(SHORT / "c4-q8-scaling"))
from route_budget import events, price_window


def read(path):
    return json.loads(path.read_bytes())


def observed(folder, rate):
    report = read(folder / "c1-trace.json")
    source = read(folder / "expert-window-source.json")
    regions = read(folder / "expert-windows.json")
    raw = gzip.decompress((folder / "expert-windows.tsv.gz").read_bytes())
    assert sha256(raw).hexdigest() == source["extracted"] == regions["activity_sha256"]
    assert (
        source["full"]
        == regions["source_activity_sha256"]
        == report["activity"]["activity_sha256"]
    )
    history = events(raw)
    by_marker = {v["marker"]: v for v in regions["windows"]}
    output = {}
    for s in report["activity"]["steps"]:
        if s["arm"] == "tuned":
            w = price_window(
                s,
                by_marker[s["marker"]],
                history,
                {"registered_host_copy_replay": rate},
            )
            assert s["counters"]["expert_upload_bytes"] == w["expert_bytes"]
            output[(s["case"], s["position"])] = (w, s)
    assert len(output) == 4
    return output


def price():
    checked = read(HERE / "original-client-check.json")
    assert (
        checked["verified_original_turn_files"] == 16
        and checked["verified_upload_grants"] == 1008
    )
    old = SHORT / "c1-q8-solo-projections"
    rate = read(SHORT / "c1-q8-route-capture/host-transfers.json")[
        "registered_host_GB_s"
    ]
    prior = observed(old, rate)
    current = observed(HERE, rate)
    assert prior.keys() == current.keys()
    compared = []
    samples = []
    for key, (w, s) in current.items():
        before, source = prior[key]
        sizes = [l["expert_bytes"] for l in w["layers"]]
        assert sizes == [l["expert_bytes"] for l in before["layers"]] and all(
            s[k] == source[k] for k in ("input", "output", "starting_positions")
        )
        samples.append((w, sizes))
        arms = {}
        for name, window, step in (
            ("field_uploads", before, source),
            ("segmented_uploads", w, s),
        ):
            arms[name] = dict(
                expert_bytes=window["expert_bytes"],
                expert_calls=window["upload_calls"],
                weight_copy_ms=window["weight_copy_ms"],
                kernel_ms=step["kernel_ms"],
                exposed_h2d_ms=step["h2d_outside_kernels_ms"],
                idle_ms=step["idle_ms"],
                wall_ms=step["wall_ms"],
                main_cpu_ms=step["main_cpu_ns"] / 1e6,
            )
        compared.append(dict(case=key[0], position=key[1], arms=arms))
    summary = {
        arm: {
            k: mean(row["arms"][arm][k] for row in compared)
            for k in compared[0]["arms"][arm]
        }
        for arm in ("field_uploads", "segmented_uploads")
    }
    return dict(
        checkpoint=read(HERE / "c1-trace.json")["checkpoint"],
        package_sha256=checked["package_sha256"],
        report_sha256=checked["report_sha256"],
        registered_rate_GB_s=rate,
        same_all_192_layer_bytes=True,
        paired_markers=compared,
        means=summary,
        service_budget=budget(samples, 1, 40, rate),
        scope="Four matching tuned case/position markers across independent serving trials, with identical native per-layer expert bytes. The benchmark orders within the combined trial isolate the projection rules under segmented uploads. Cross-trial profiler changes remain sensitive to host load and tracing. The service budget assumes perfect within-layer overlap at the measured registered copy rate and zero additional exposed CPU time.",
    )


if __name__ == "__main__":
    data = price()
    (HERE / "qualified-profile.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data["means"])
    print(data["service_budget"]["current_kernel_perfect_overlap_tok_s"])
